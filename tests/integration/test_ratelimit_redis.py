"""Integration tests against real Redis Stack for atomic RPM token bucket rate limiting."""

import asyncio
import json
import math
import os
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import Settings
from app.main import create_app
from app.pipeline.ratelimit import (
    RPM_BUCKET_TTL_SECONDS,
    RPMRateLimiter,
    rpm_bucket_key,
    tpm_bucket_key,
)
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


async def _redis_available(redis_url: str) -> bool:
    redis = Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.0)
    try:
        await redis.ping()
        return True
    except Exception:
        return False
    finally:
        await redis.aclose()


async def test_real_redis_atomicity_250_concurrent_requests() -> None:
    """Fire 250 concurrent requests at rpm_limit=10 and verify at most 10 succeed."""
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    if not await _redis_available(redis_url):
        pytest.skip("Redis is not reachable on localhost")

    key_id = uuid.uuid4()
    bucket_key = rpm_bucket_key(key_id)
    rpm_limit = 10
    total_requests = 250

    redis = Redis.from_url(redis_url, decode_responses=True)
    mock_app = create_mock_app(MockSettings(output_tokens=2))
    upstream_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))

    auth_key = AuthenticatedKey(
        id=key_id,
        name="atomicity-test",
        key_prefix="gw_live_atomic",
        rpm_limit=rpm_limit,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="atomicity-test",
        is_active=True,
    )
    app = create_app(
        settings=Settings(_env_file=None, admin_token="integration-admin-secret"),
        http_client=upstream_client,
        redis_client=redis,
    )
    app.dependency_overrides[require_api_key] = lambda: auth_key

    try:
        await redis.delete(bucket_key)
        start = time.perf_counter()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as client:

            async def send_one() -> httpx.Response:
                return await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": "ping"}]},
                )

            responses = await asyncio.gather(*(send_one() for _ in range(total_requests)))
        elapsed_seconds = time.perf_counter() - start

        allowed = [r for r in responses if r.status_code == 200]
        limited = [r for r in responses if r.status_code == 429]
        max_allowed = rpm_limit + math.ceil(elapsed_seconds * rpm_limit / 60.0) + 0

        assert len(allowed) + len(limited) == total_requests
        assert 1 <= len(allowed) <= max_allowed, (
            f"allowed={len(allowed)} exceeded max_allowed={max_allowed} "
            f"(limit={rpm_limit}, elapsed_seconds={elapsed_seconds:.4f}s)"
        )
        assert len(limited) >= total_requests - max_allowed, (
            f"limited={len(limited)} below expected={total_requests - max_allowed} "
            f"(allowed={len(allowed)}, elapsed_seconds={elapsed_seconds:.4f}s)"
        )

        for resp in allowed:
            assert resp.headers["X-RateLimit-Limit"] == str(rpm_limit)
            assert int(resp.headers["X-RateLimit-Remaining"]) >= 0
            assert int(resp.headers["X-RateLimit-Reset"]) > 0

        for resp in limited:
            assert resp.json()["error"]["code"] == "rate_limit_exceeded"
            assert resp.headers["X-RateLimit-Limit"] == str(rpm_limit)
            assert resp.headers["X-RateLimit-Remaining"] == "0"
            assert int(resp.headers["Retry-After"]) >= 1
            assert int(resp.headers["X-RateLimit-Reset"]) > 0

        ttl = await redis.ttl(bucket_key)
        assert 0 < ttl <= RPM_BUCKET_TTL_SECONDS
    finally:
        await redis.delete(bucket_key, tpm_bucket_key(key_id))
        await upstream_client.aclose()
        await redis.aclose()


async def test_real_redis_bucket_ttl_and_refill() -> None:
    """Verify bucket expires idle keys and refills tokens over real Redis TIME."""
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    if not await _redis_available(redis_url):
        pytest.skip("Redis is not reachable on localhost")

    key_id = uuid.uuid4()
    bucket_key = rpm_bucket_key(key_id)
    # 120 RPM = 2 tokens/second -> 1 token refills in 0.5 s.
    auth_key = AuthenticatedKey(
        id=key_id,
        name="refill-test",
        key_prefix="gw_live_refill",
        rpm_limit=120,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="refill-test",
        is_active=True,
    )
    redis = Redis.from_url(redis_url, decode_responses=True)
    limiter = RPMRateLimiter()

    try:
        await redis.delete(bucket_key)
        # Drain full bucket of 120 tokens in one call (cost=120)
        first = await limiter.check_rpm(redis, auth_key, cost=120)
        assert first.allowed is True
        assert first.remaining == 0

        denied = await limiter.check_rpm(redis, auth_key, cost=1)
        assert denied.allowed is False
        assert denied.retry_after_seconds >= 1

        ttl = await redis.ttl(bucket_key)
        assert 0 < ttl <= RPM_BUCKET_TTL_SECONDS

        # Wait slightly over 0.5s so at least 1 token refills via Redis TIME
        await asyncio.sleep(0.6)
        refilled = await limiter.check_rpm(redis, auth_key, cost=1)
        assert refilled.allowed is True
    finally:
        await redis.delete(bucket_key)
        await redis.aclose()


async def test_real_redis_tpm_reserve_refund_and_no_half_consumed_rpm() -> None:
    """Verify TPM reservation at admission, refund from actual usage, and atomic RPM/TPM."""
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    if not await _redis_available(redis_url):
        pytest.skip("Redis is not reachable on localhost")

    key_id = uuid.uuid4()
    rpm_key = rpm_bucket_key(key_id)
    tpm_key = tpm_bucket_key(key_id)
    redis = Redis.from_url(redis_url, decode_responses=True)
    mock_app = create_mock_app(MockSettings(output_tokens=4))
    upstream_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))

    auth_key = AuthenticatedKey(
        id=key_id,
        name="tpm-reserve-refund",
        key_prefix="gw_live_tpm",
        rpm_limit=10,
        tpm_limit=100,
        daily_budget_usd=None,
        cache_namespace="tpm-reserve-refund",
        is_active=True,
    )
    app = create_app(
        settings=Settings(_env_file=None, admin_token="integration-admin-secret"),
        http_client=upstream_client,
        redis_client=redis,
    )
    app.dependency_overrides[require_api_key] = lambda: auth_key

    try:
        await redis.delete(rpm_key, tpm_key)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as client:
            # 1. Request that exceeds tpm_limit (max_tokens=98 + prompt > 100) -> 429
            #    and MUST NOT consume an RPM token.
            over_tpm = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 98,
                },
            )
            assert over_tpm.status_code == 429
            assert over_tpm.headers["X-RateLimit-Remaining"] == "10"
            assert await redis.hget(rpm_key, "tokens") is None

            # 2. Non-streaming request reserves ~86 tokens (prompt + max_tokens=80),
            #    mock actually uses 1 prompt + 4 completion = 5 total tokens -> refunds ~81.
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 80,
                },
            )
            assert resp.status_code == 200
            assert resp.headers["X-RateLimit-Remaining"] == "9"
            tpm_raw = await redis.hget(tpm_key, "tokens")
            assert tpm_raw is not None
            tpm_after = float(tpm_raw)
            assert 95.0 <= tpm_after <= 96.0, f"Expected ~95 tokens after refund, got {tpm_after}"

            # 3. Streaming request with include_usage=True reserves ~86, uses 5 -> ~90 left.
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 80,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as stream_resp:
                assert stream_resp.status_code == 200
                _ = await stream_resp.aread()

            tpm_raw_after_stream = await redis.hget(tpm_key, "tokens")
            assert tpm_raw_after_stream is not None
            tpm_after_stream = float(tpm_raw_after_stream)
            assert 90.0 <= tpm_after_stream <= 92.0, (
                f"Expected ~90 tokens after streaming refund, got {tpm_after_stream}"
            )
    finally:
        await redis.delete(rpm_key, tpm_key)
        await upstream_client.aclose()
        await redis.aclose()


async def test_real_redis_disconnected_stream_still_refunds() -> None:
    """Verify a client disconnect mid-stream triggers Shielded TPM refund in real Redis."""
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    if not await _redis_available(redis_url):
        pytest.skip("Redis is not reachable on localhost")

    gate = asyncio.Event()

    class GatedUpstream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"hello"},'
                b'"finish_reason":null}]}\n\n'
            )
            await gate.wait()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=GatedUpstream(),
        )

    key_id = uuid.uuid4()
    rpm_key = rpm_bucket_key(key_id)
    tpm_key = tpm_bucket_key(key_id)
    redis = Redis.from_url(redis_url, decode_responses=True)
    upstream_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    auth_key = AuthenticatedKey(
        id=key_id,
        name="disconnect-refund",
        key_prefix="gw_live_disc",
        rpm_limit=10,
        tpm_limit=100,
        daily_budget_usd=None,
        cache_namespace="disconnect-refund",
        is_active=True,
    )
    app = create_app(
        settings=Settings(_env_file=None, admin_token="integration-admin-secret"),
        http_client=upstream_client,
        redis_client=redis,
    )
    app.dependency_overrides[require_api_key] = lambda: auth_key

    body = json.dumps(
        {
            "model": "fast",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 80,
            "stream": True,
        }
    ).encode()
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await receive_queue.put({"type": "http.request", "body": body, "more_body": False})
    send_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        return await receive_queue.get()

    async def send(message: dict[str, Any]) -> None:
        await send_queue.put(message)

    try:
        await redis.delete(rpm_key, tpm_key)
        app_task = asyncio.create_task(app(scope, receive, send))

        start_msg = await asyncio.wait_for(send_queue.get(), timeout=2.0)
        assert start_msg["status"] == 200
        first_chunk = await asyncio.wait_for(send_queue.get(), timeout=2.0)
        assert b"hello" in first_chunk["body"]

        # While reserved (~86 tokens deducted -> ~14 remaining), disconnect the client.
        reserved_tokens_raw = await redis.hget(tpm_key, "tokens")
        assert reserved_tokens_raw is not None
        assert float(reserved_tokens_raw) < 20.0

        await receive_queue.put({"type": "http.disconnect"})
        await asyncio.wait_for(app_task, timeout=2.0)

        # Refund must have fired inside shielded finally block (~6 prompt + 1 completion = 7 used)
        refunded_raw = await redis.hget(tpm_key, "tokens")
        assert refunded_raw is not None
        refunded_tokens = float(refunded_raw)
        assert refunded_tokens >= 90.0, (
            f"Expected unused max_tokens refunded on disconnect (>=90), got {refunded_tokens}"
        )
    finally:
        gate.set()
        await redis.delete(rpm_key, tpm_key)
        await upstream_client.aclose()
        await redis.aclose()


async def test_real_redis_refund_expired_or_full_bucket_caps_at_capacity_and_fresh_timestamp() -> (
    None
):
    """Refunding an expired or already-full bucket must cap at capacity with fresh Redis TIME."""
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    if not await _redis_available(redis_url):
        pytest.skip("Redis is not reachable on localhost")

    key_id = uuid.uuid4()
    tpm_key = tpm_bucket_key(key_id)
    tpm_limit = 100
    auth_key = AuthenticatedKey(
        id=key_id,
        name="refund-edge",
        key_prefix="gw_live_edge",
        rpm_limit=10,
        tpm_limit=tpm_limit,
        daily_budget_usd=None,
        cache_namespace="refund-edge",
        is_active=True,
    )
    redis = Redis.from_url(redis_url, decode_responses=True)
    limiter = RPMRateLimiter()

    try:
        # 1. Expired / missing key: refund must cap at capacity and set fresh Redis TIME
        await redis.delete(tpm_key)
        redis_sec, redis_usec = await redis.time()
        now_ms = int(redis_sec) * 1000 + int(redis_usec) // 1000

        res_expired = await limiter.refund_tpm(
            redis, auth_key, reserved_tokens=80, actual_tokens=10
        )
        assert res_expired is not None
        rem_expired, _ = res_expired
        assert rem_expired == tpm_limit

        stored = await redis.hgetall(tpm_key)
        assert float(stored["tokens"]) <= float(tpm_limit)
        assert float(stored["tokens"]) == float(tpm_limit)
        last_ms_expired = int(stored["last_ms"])
        assert abs(last_ms_expired - now_ms) < 5_000, (
            f"Expected fresh Redis TIME last_ms near {now_ms}, got {last_ms_expired}"
        )
        ttl_expired = await redis.ttl(tpm_key)
        assert 0 < ttl_expired <= RPM_BUCKET_TTL_SECONDS

        # 2. Already-full bucket: refund must never exceed capacity and refreshes timestamp
        await asyncio.sleep(0.05)
        redis_sec2, redis_usec2 = await redis.time()
        now_ms2 = int(redis_sec2) * 1000 + int(redis_usec2) // 1000

        res_full = await limiter.refund_tpm(
            redis, auth_key, reserved_tokens=60, actual_tokens=5
        )
        assert res_full is not None
        assert res_full[0] == tpm_limit
        stored_full = await redis.hgetall(tpm_key)
        assert float(stored_full["tokens"]) == float(tpm_limit)
        assert int(stored_full["last_ms"]) >= last_ms_expired
        assert abs(int(stored_full["last_ms"]) - now_ms2) < 5_000

        # 3. Actual > reserved: no extra debit occurs
        res_over = await limiter.refund_tpm(
            redis, auth_key, reserved_tokens=20, actual_tokens=35
        )
        assert res_over is None
    finally:
        await redis.delete(tpm_key)
        await redis.aclose()
