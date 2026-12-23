"""Unit tests for the RPM Redis Lua token bucket rate limiter and gateway headers."""

import io
import json
import logging
import uuid
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.auth import AuthenticatedKey, hash_api_key, require_api_key
from app.core.config import Settings
from app.core.redis_backoff import RedisBackoff
from app.db.log_writer import RequestLogWriter
from app.db.models import APIKey
from app.db.session import get_db_session
from app.main import create_app
from app.pipeline.ratelimit import (
    ADMIT_RPM_TPM_LUA,
    TPM_REFUND_LUA,
    FailOpenCounter,
    RPMRateLimiter,
    rpm_bucket_key,
    tpm_bucket_key,
)
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app
from tests.unit.test_auth import FakeSessionFactory


class _InMemoryBucketRedis:
    """Deterministic in-memory stand-in matching RPM, combined admit, and TPM refund Lua scripts."""

    def __init__(self, *, now_ms: int = 1_700_000_000_000) -> None:
        self.now_ms = now_ms
        self.buckets: dict[str, tuple[float, int]] = {}
        self.last_ttl: int | None = None

    def _refill(self, key: str, cap: float, window_ms: int) -> tuple[float, float]:
        rate = cap / float(window_ms)
        tokens, last_ms = self.buckets.get(key, (cap, self.now_ms))
        elapsed = max(0, self.now_ms - last_ms)
        return min(cap, tokens + elapsed * rate), rate

    def _reset_epoch(self, cap: float, tokens: float, rate: float) -> int:
        reset_after_ms = max(0, int(-(-(cap - tokens) // rate)))
        return int(-(-(self.now_ms + reset_after_ms) // 1000))

    async def eval(
        self,
        script: str,
        numkeys: int,
        *args: Any,
    ) -> list[int]:
        if script == ADMIT_RPM_TPM_LUA and int(numkeys) == 2:
            rpm_key, tpm_key = str(args[0]), str(args[1])
            rpm_cap, rpm_cost = int(args[2]), int(args[3])
            tpm_cap, tpm_cost = int(args[4]), int(args[5])
            window_ms, ttl_seconds = int(args[6]), int(args[7])
            self.last_ttl = ttl_seconds

            rpm_tokens, rpm_rate = (
                self._refill(rpm_key, float(rpm_cap), window_ms) if rpm_cap > 0 else (0.0, 0.0)
            )
            tpm_tokens, tpm_rate = (
                self._refill(tpm_key, float(tpm_cap), window_ms) if tpm_cap > 0 else (0.0, 0.0)
            )

            rpm_ok = rpm_cap <= 0 or rpm_cost <= 0 or rpm_tokens >= rpm_cost
            tpm_ok = tpm_cap <= 0 or tpm_cost <= 0 or tpm_tokens >= tpm_cost
            allowed = 1 if (rpm_ok and tpm_ok) else 0
            rejected_by = 0
            rpm_retry_ms = 0
            tpm_retry_ms = 0

            if allowed:
                if rpm_cap > 0 and rpm_cost > 0:
                    rpm_tokens -= rpm_cost
                    self.buckets[rpm_key] = (rpm_tokens, self.now_ms)
                if tpm_cap > 0 and tpm_cost > 0:
                    tpm_tokens -= tpm_cost
                    self.buckets[tpm_key] = (tpm_tokens, self.now_ms)
            else:
                if not rpm_ok and not tpm_ok:
                    rejected_by = 3
                elif not rpm_ok:
                    rejected_by = 1
                else:
                    rejected_by = 2
                if not rpm_ok:
                    rpm_retry_ms = int(-(-(rpm_cost - rpm_tokens) // rpm_rate))
                if not tpm_ok:
                    tpm_retry_ms = int(-(-(tpm_cost - tpm_tokens) // tpm_rate))

            rpm_rem = max(0, int(rpm_tokens)) if rpm_cap > 0 else 0
            rpm_rst = self._reset_epoch(float(rpm_cap), rpm_tokens, rpm_rate) if rpm_cap > 0 else 0
            tpm_rem = max(0, int(tpm_tokens)) if tpm_cap > 0 else 0
            tpm_rst = self._reset_epoch(float(tpm_cap), tpm_tokens, tpm_rate) if tpm_cap > 0 else 0
            return [
                allowed,
                rpm_rem,
                rpm_retry_ms,
                rpm_rst,
                tpm_rem,
                tpm_retry_ms,
                tpm_rst,
                rejected_by,
            ]

        if script == TPM_REFUND_LUA:
            key = str(args[0])
            cap, delta = float(args[1]), float(args[2])
            window_ms, ttl_seconds = int(args[3]), int(args[4])
            self.last_ttl = ttl_seconds
            tokens, rate = self._refill(key, cap, window_ms)
            tokens = min(cap, max(0.0, tokens + delta))
            self.buckets[key] = (tokens, self.now_ms)
            return [max(0, int(tokens)), self._reset_epoch(cap, tokens, rate)]

        # Single-bucket RPM_TOKEN_BUCKET_LUA fallback
        key = str(args[0])
        cap, cost = float(args[1]), float(args[2])
        window_ms, ttl_seconds = int(args[3]), int(args[4])
        self.last_ttl = ttl_seconds
        tokens, rate = self._refill(key, cap, window_ms)
        allowed = 0
        retry_after_ms = 0
        if tokens >= cost:
            allowed = 1
            tokens -= cost
        else:
            retry_after_ms = int(-(-(cost - tokens) // rate))
        self.buckets[key] = (tokens, self.now_ms)
        return [allowed, max(0, int(tokens)), retry_after_ms, self._reset_epoch(cap, tokens, rate)]

    async def delete(self, *_keys: str) -> int:
        return 0

    async def aclose(self) -> None:
        return None


class _DownRedis:
    async def eval(self, *_args: object) -> list[int]:
        raise RedisConnectionError("Connection refused")

    async def delete(self, *_keys: str) -> int:
        return 0

    async def aclose(self) -> None:
        return None


def _make_key(rpm_limit: int = 5) -> AuthenticatedKey:
    return AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000099"),
        name="rl-test",
        key_prefix="gw_live_rltest",
        rpm_limit=rpm_limit,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="rl-test",
        is_active=True,
    )


def _make_gateway(
    redis_client: Any,
    key: AuthenticatedKey,
) -> tuple[FastAPI, httpx.AsyncClient]:
    mock_app = create_mock_app(MockSettings(output_tokens=4))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="rl-admin-secret-token"),
        http_client=http_client,
        redis_client=redis_client,
        log_writer=RequestLogWriter(None),
    )
    app.dependency_overrides[require_api_key] = lambda: key
    return app, http_client


async def test_rpm_unlimited_zero_skips_redis_and_headers() -> None:
    down_redis = _DownRedis()
    counter = FailOpenCounter()
    limiter = RPMRateLimiter(fail_open_counter=counter)

    result = await limiter.check_rpm(down_redis, _make_key(rpm_limit=0))  # type: ignore[arg-type]
    assert result.allowed is True
    assert result.unlimited is True
    assert result.headers() == {}
    assert counter.value == 0


async def test_rpm_fail_open_logs_warning_and_increments_counter() -> None:
    stream = io.StringIO()
    root = logging.getLogger()
    prev_stream = None
    if root.handlers and hasattr(root.handlers[0], "stream"):
        prev_stream = root.handlers[0].stream  # type: ignore[attr-defined]
        root.handlers[0].setStream(stream)  # type: ignore[attr-defined]

    counter = FailOpenCounter()
    limiter = RPMRateLimiter(fail_open_counter=counter)
    try:
        result = await limiter.check_rpm(_DownRedis(), _make_key(rpm_limit=10))  # type: ignore[arg-type]
    finally:
        if prev_stream is not None and root.handlers:
            root.handlers[0].setStream(prev_stream)  # type: ignore[attr-defined]

    assert result.allowed is True
    assert result.fail_open is True
    assert result.headers() == {}
    assert counter.value == 1

    records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert any(r.get("event") == "rate_limit_redis_unavailable_fail_open" for r in records)


async def test_gateway_returns_ratelimit_headers_and_429_with_retry_after() -> None:
    fake_redis = _InMemoryBucketRedis(now_ms=1_700_000_000_000)
    key = _make_key(rpm_limit=2)
    app, http_client = _make_gateway(fake_redis, key)

    try:
        with TestClient(app) as client:
            # 1st non-streaming request allowed -> remaining 1
            r1 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "one"}]},
            )
            assert r1.status_code == 200
            assert r1.headers["X-RateLimit-Limit"] == "2"
            assert r1.headers["X-RateLimit-Remaining"] == "1"
            assert r1.headers["X-RateLimit-Remaining-Requests"] == "1"
            assert int(r1.headers["X-RateLimit-Reset"]) >= 1_700_000_000

            # 2nd streaming request allowed -> remaining 0
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "two"}],
                    "stream": True,
                },
            )
            assert r2.status_code == 200
            assert r2.headers["X-RateLimit-Limit"] == "2"
            assert r2.headers["X-RateLimit-Remaining"] == "0"
            assert int(r2.headers["X-RateLimit-Reset"]) >= 1_700_000_000

            # 3rd request exceeds bucket -> 429 with Retry-After, X-RateLimit-*, and X-Request-Id
            r3 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "three"}]},
            )
            assert r3.status_code == 429
            assert r3.json()["error"]["code"] == "rate_limit_exceeded"
            assert r3.headers.get("X-Request-Id")
            assert r3.headers["X-RateLimit-Limit"] == "2"
            assert r3.headers["X-RateLimit-Remaining"] == "0"
            assert r3.headers["Retry-After"] == "30"
            assert int(r3.headers["X-RateLimit-Reset"]) >= 1_700_000_000

            # Advance clock by 30s -> 1 token refills -> request succeeds again
            fake_redis.now_ms += 30_000
            r4 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "four"}]},
            )
            assert r4.status_code == 200
            assert r4.headers["X-RateLimit-Remaining"] == "0"
    finally:
        await http_client.aclose()


async def test_admin_can_create_and_update_unlimited_zero_rpm_key() -> None:
    session_factory = FakeSessionFactory()
    fake_redis = _InMemoryBucketRedis()
    mock_app = create_mock_app(MockSettings(output_tokens=4))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="rl-admin-secret-token"),
        http_client=http_client,
        session_factory=session_factory,  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )

    async def _override_db_session() -> Any:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db_session
    admin_headers = {"Authorization": "Bearer rl-admin-secret-token"}

    try:
        with TestClient(app) as client:
            created = client.post(
                "/admin/keys",
                json={"name": "unlimited-key", "rpm_limit": 0},
                headers=admin_headers,
            )
            assert created.status_code == 201
            assert created.json()["rpm_limit"] == 0
            key_id = created.json()["id"]

            patched = client.patch(
                f"/admin/keys/{key_id}",
                json={"rpm_limit": 10},
                headers=admin_headers,
            )
            assert patched.status_code == 200
            assert patched.json()["rpm_limit"] == 10

            patched_back = client.patch(
                f"/admin/keys/{key_id}",
                json={"rpm_limit": 0},
                headers=admin_headers,
            )
            assert patched_back.status_code == 200
            assert patched_back.json()["rpm_limit"] == 0
    finally:
        await http_client.aclose()


def test_rpm_bucket_key_format() -> None:
    uid = uuid.UUID("12345678-1234-5678-1234-567812345678")
    assert rpm_bucket_key(uid) == "gw:rl:12345678-1234-5678-1234-567812345678:rpm"


async def test_validation_and_413_errors_do_not_consume_rate_limit_tokens() -> None:
    fake_redis = _InMemoryBucketRedis(now_ms=1_700_000_000_000)
    key = _make_key(rpm_limit=2)
    mock_app = create_mock_app(MockSettings(output_tokens=4))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="rl-admin-secret-token",
            max_request_body_bytes=200,
        ),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        with TestClient(app) as client:
            bad = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": []},
            )
            assert bad.status_code == 400

            too_large = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "x" * 250}]},
            )
            assert too_large.status_code == 413

            ok = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert ok.status_code == 200
            # Bucket still had all 2 tokens before `ok`, so remaining is 1.
            assert ok.headers["X-RateLimit-Remaining"] == "1"
    finally:
        await http_client.aclose()


class _FlakyRedis:
    """Redis test double that toggles failures and counts actual Redis calls."""

    def __init__(self, *, fail: bool = True) -> None:
        self.fail = fail
        self.get_calls = 0
        self.set_calls = 0
        self.eval_calls = 0
        self.store: dict[str, str] = {}
        self.bucket = _InMemoryBucketRedis()

    async def get(self, key: str) -> str | None:
        self.get_calls += 1
        if self.fail:
            raise RedisConnectionError("Redis down")
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        del ex
        self.set_calls += 1
        if self.fail:
            raise RedisConnectionError("Redis down")
        self.store[key] = value
        return True

    async def eval(
        self,
        script: str,
        numkeys: int,
        *args: Any,
    ) -> list[int]:
        self.eval_calls += 1
        if self.fail:
            raise RedisConnectionError("Redis down")
        return await self.bucket.eval(script, numkeys, *args)

    async def aclose(self) -> None:
        return None


async def test_redis_backoff_skips_redis_and_retries_after_expiry() -> None:
    now = [100.0]
    backoff = RedisBackoff(backoff_seconds=5.0, clock=lambda: now[0])
    counter = FailOpenCounter()
    limiter = RPMRateLimiter(fail_open_counter=counter, backoff=backoff)
    flaky = _FlakyRedis(fail=True)
    key = _make_key(rpm_limit=5)

    # 1. First failure hits Redis once and opens the 5s backoff window
    r1 = await limiter.check_rpm(flaky, key)  # type: ignore[arg-type]
    assert r1.allowed is True
    assert r1.fail_open is True
    assert flaky.eval_calls == 1
    assert counter.value == 1

    # 2. Within backoff window (t+2s): Redis is skipped completely
    now[0] = 102.0
    r2 = await limiter.check_rpm(flaky, key)  # type: ignore[arg-type]
    assert r2.allowed is True
    assert r2.fail_open is True
    assert flaky.eval_calls == 1
    assert counter.value == 2

    # 3. Redis recovers and backoff expires (t+5.1s): Redis is retried and enforced
    flaky.fail = False
    now[0] = 105.1
    r3 = await limiter.check_rpm(flaky, key)  # type: ignore[arg-type]
    assert r3.allowed is True
    assert r3.fail_open is False
    assert r3.remaining == 4
    assert flaky.eval_calls == 2


async def test_shared_redis_backoff_across_auth_cache_and_rate_limiter() -> None:
    now = [200.0]
    flaky = _FlakyRedis(fail=True)
    session_factory = FakeSessionFactory()
    raw_key = "gw_live_backoff_test_key_1234567890"
    key_id = uuid.uuid4()
    session_factory.db[key_id] = APIKey(
        id=key_id,
        name="backoff-key",
        key_hash=hash_api_key(raw_key),
        key_prefix=raw_key[:16],
        rpm_limit=10,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="backoff",
        is_active=True,
    )

    mock_app = create_mock_app(MockSettings(output_tokens=4))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="rl-admin-secret-token",
            redis_fail_backoff_seconds=5.0,
        ),
        http_client=http_client,
        session_factory=session_factory,  # type: ignore[arg-type]
        redis_client=flaky,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    shared_backoff = RedisBackoff(backoff_seconds=5.0, clock=lambda: now[0])
    app.state.redis_backoff = shared_backoff
    app.state.rate_limiter = RPMRateLimiter(backoff=shared_backoff)
    headers = {"Authorization": f"Bearer {raw_key}"}

    try:
        with TestClient(app) as client:
            # First request: auth cache get fails once -> opens backoff; set & rate limiter skip!
            resp1 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "1"}]},
                headers=headers,
            )
            assert resp1.status_code == 200
            assert flaky.get_calls == 1
            assert flaky.set_calls == 0
            assert flaky.eval_calls == 0

            # Second request within 5s backoff: zero Redis calls across auth and rate limiter
            now[0] = 203.0
            resp2 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "2"}]},
                headers=headers,
            )
            assert resp2.status_code == 200
            assert flaky.get_calls == 1
            assert flaky.set_calls == 0
            assert flaky.eval_calls == 0

            # Recover Redis and advance past 5s backoff -> auth cache & rate limiter retry Redis
            flaky.fail = False
            now[0] = 205.5
            resp3 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "3"}]},
                headers=headers,
            )
            assert resp3.status_code == 200
            assert flaky.get_calls == 2
            assert flaky.set_calls == 1
            # 1 eval for admission + 1 eval for TPM refund after completion
            assert flaky.eval_calls == 2
            assert resp3.headers["X-RateLimit-Limit"] == "10"
            assert resp3.headers["X-RateLimit-Remaining"] == "9"
    finally:
        await http_client.aclose()


async def test_tpm_rejection_does_not_consume_rpm_and_uses_default_max_tokens() -> None:
    fake_redis = _InMemoryBucketRedis(now_ms=1_700_000_000_000)
    key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000101"),
        name="tpm-test",
        key_prefix="gw_live_tpm",
        rpm_limit=5,
        tpm_limit=100,
        daily_budget_usd=None,
        cache_namespace="tpm-test",
        is_active=True,
    )
    mock_app = create_mock_app(MockSettings(output_tokens=4))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="rl-admin-secret-token",
            default_max_tokens=150,
        ),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        with TestClient(app) as client:
            # 1. Request omits max_tokens -> default_max_tokens=150 > tpm_limit=100 -> 429
            rejected = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert rejected.status_code == 429
            assert rejected.headers["X-RateLimit-Limit"] == "5"
            # RPM token MUST NOT have been consumed when TPM rejected
            assert rejected.headers["X-RateLimit-Remaining"] == "5"
            assert int(rejected.headers["Retry-After"]) >= 1

            # 2. Small max_tokens=20 succeeds and still sees 4 remaining RPM tokens (5 -> 4)
            allowed = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 20,
                },
            )
            assert allowed.status_code == 200
            assert allowed.headers["X-RateLimit-Remaining"] == "4"
            assert allowed.headers["X-RateLimit-Limit-Tokens"] == "100"
            # Mock returned 1 prompt + 4 completion = 5 total tokens -> 100 - 5 = 95 remaining
            assert allowed.headers["X-RateLimit-Remaining-Tokens"] == "95"
    finally:
        await http_client.aclose()


async def test_tpm_full_refund_on_upstream_error() -> None:
    fake_redis = _InMemoryBucketRedis(now_ms=1_700_000_000_000)
    key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000102"),
        name="tpm-err",
        key_prefix="gw_live_tpmerr",
        rpm_limit=10,
        tpm_limit=100,
        daily_budget_usd=None,
        cache_namespace="tpm-err",
        is_active=True,
    )
    mock_app = create_mock_app(MockSettings(error_rate=1.0, error_status_code=500))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="rl-admin-secret-token"),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "fail"}],
                    "max_tokens": 80,
                },
            )
            assert resp.status_code == 502
            # Reserved tokens were fully refunded (100 tokens intact in bucket)
            tpm_tokens, _ = fake_redis.buckets[tpm_bucket_key(key.id)]
            assert tpm_tokens == 100.0
    finally:
        await http_client.aclose()
