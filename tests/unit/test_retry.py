"""Unit tests for S17 timeouts, exponential jitter retries, retry budget, and cancellation."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client.parser import text_string_to_metric_families

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import (
    AliasConfig,
    CandidateConfig,
    ModelsConfig,
    PricingConfig,
    ProviderConfig,
    Settings,
)
from app.db.log_writer import RequestLogWriter
from app.db.models import RequestLog
from app.main import create_app
from app.metrics import GatewayMetrics
from app.pipeline.cache import ExactCache
from app.pipeline.ratelimit import RPMRateLimiter
from app.pipeline.retry import ProviderRetryBudget
from app.pipeline.semantic_cache import DeterministicFakeEmbedder, SemanticCache
from app.providers.base import parse_retry_after
from tests.unit.test_semantic_cache import _InMemoryVectorSearchRedis


class FakeClock:
    """Deterministic monotonic test clock; advances strictly via `advance()` / fake sleep."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ListLogWriter(RequestLogWriter):
    def __init__(self) -> None:
        super().__init__(None)
        self.entries: list[RequestLog] = []

    def enqueue(self, entry: RequestLog) -> bool:
        self.entries.append(entry)
        return True


def _sample_value(
    metrics_text: str,
    metric_name: str,
    labels: dict[str, str] | None = None,
) -> float:
    families = {f.name: f for f in text_string_to_metric_families(metrics_text)}
    base = metric_name.removesuffix("_total")
    family = families.get(metric_name) or families.get(base)
    if family is None:
        return 0.0
    target = labels or {}
    for sample in family.samples:
        if sample.name == metric_name and sample.labels == target:
            return float(sample.value)
    return 0.0


def _test_key(uid: str = "00000000-0000-0000-0000-000000000717") -> AuthenticatedKey:
    return AuthenticatedKey(
        id=uuid.UUID(uid),
        name="retry-unit-key",
        key_prefix="gw_live_retry",
        rpm_limit=100,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="retry-ns",
        semantic_cache_enabled=True,
        is_active=True,
    )


def _ok_payload(
    *,
    cid: str = "chatcmpl-ok",
    content: str = "final answer",
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
) -> dict[str, Any]:
    return {
        "id": cid,
        "object": "chat.completion",
        "created": 1700000000,
        "model": "mock-small",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _make_gateway(
    *,
    handler: Any,
    settings: Settings | None = None,
    clock: FakeClock | None = None,
    sleeps: list[float] | None = None,
    rng_val: float = 0.5,
    on_sleep: Any = None,
    rate_limiter: RPMRateLimiter | None = None,
    redis_client: Any = None,
    retry_budget: ProviderRetryBudget | None = None,
    pricing_config: PricingConfig | None = None,
) -> tuple[FastAPI, httpx.AsyncClient, _ListLogWriter, GatewayMetrics, list[float]]:
    fake_clock = clock or FakeClock()
    recorded_sleeps = sleeps if sleeps is not None else []

    async def fake_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)
        if on_sleep is not None:
            res = on_sleep(delay)
            if asyncio.iscoroutine(res):
                await res
        else:
            fake_clock.advance(delay)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    log_writer = _ListLogWriter()
    metrics = GatewayMetrics()
    cfg = settings or Settings(
        _env_file=None,
        admin_token="retry-unit-admin-secret",
        upstream_max_retries=2,
        upstream_retry_base_delay_seconds=0.4,
        upstream_retry_max_delay_seconds=5.0,
        upstream_retry_after_max_seconds=30.0,
        upstream_total_timeout_seconds=60.0,
    )
    single_candidate_models = ModelsConfig(
        providers={"mock": ProviderConfig(supports_stream_usage=True)},
        aliases={
            "fast": AliasConfig(
                candidates=[CandidateConfig(provider="mock", model="mock-small")]
            )
        },
    )
    app = create_app(
        settings=cfg,
        models_config=single_candidate_models,
        pricing_config=pricing_config,
        http_client=http_client,
        redis_client=redis_client,
        log_writer=log_writer,
        metrics=metrics,
        retry_budget=retry_budget,
        retry_clock=fake_clock,
        retry_sleep=fake_sleep,
        retry_rng=lambda: rng_val,
    )
    if rate_limiter is not None:
        app.state.rate_limiter = rate_limiter
    key = _test_key()
    app.dependency_overrides[require_api_key] = lambda: key
    return app, http_client, log_writer, metrics, recorded_sleeps


class _SpyRateLimiter(RPMRateLimiter):
    def __init__(self, tpm_limit: int = 1000) -> None:
        super().__init__()
        self.tpm_limit = tpm_limit
        self.admissions = 0
        self.refunds: list[tuple[int, int]] = []

    async def check_admission(
        self,
        redis_client: Any,
        api_key: AuthenticatedKey,
        *,
        reserved_tokens: int,
    ) -> Any:
        del redis_client, api_key
        from app.pipeline.ratelimit import RateLimitResult

        self.admissions += 1
        return RateLimitResult(
            allowed=True,
            limit=100,
            remaining=99,
            reset_epoch=2000,
            tpm_limit=self.tpm_limit,
            tpm_remaining=self.tpm_limit - reserved_tokens,
            tpm_reserved=reserved_tokens,
            tpm_unlimited=False,
        )

    async def refund_tpm(
        self,
        redis_client: Any,
        api_key: AuthenticatedKey,
        *,
        reserved_tokens: int,
        actual_tokens: int,
    ) -> tuple[int, int] | None:
        del redis_client, api_key
        self.refunds.append((reserved_tokens, actual_tokens))
        return self.tpm_limit - actual_tokens, 2000


async def test_success_after_one_retry_billing_logs_and_metrics_counted_once() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": {"message": "transient overload"}})
        return httpx.Response(
            200,
            json=_ok_payload(prompt_tokens=12, completion_tokens=18),
        )

    clock = FakeClock()
    spy_rl = _SpyRateLimiter(tpm_limit=5000)
    pricing = PricingConfig.model_validate(
        {
            "models": {
                "mock-small": {
                    "input_per_million_usd": "10.0",
                    "output_per_million_usd": "20.0",
                    "billing_label": "test",
                    "source_url": "https://example.test",
                    "effective_date": "2026-01-01",
                }
            }
        }
    )
    app, client, log_writer, _metrics, sleeps = _make_gateway(
        handler=handler,
        clock=clock,
        rng_val=0.5,
        rate_limiter=spy_rl,
        pricing_config=pricing,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200
            assert resp.json()["usage"]["total_tokens"] == 30
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        await client.aclose()

    assert attempts == 2
    # Retry 0 has exp_cap = 0.4 * 2^0 = 0.4, rng=0.5 -> sleep = 0.2s (via fake_sleep)
    assert sleeps == [pytest.approx(0.2)]
    assert clock.now == pytest.approx(100.2)

    # Admission reserved once, refunded once with actual successful attempt tokens (30)
    assert spy_rl.admissions == 1
    assert len(spy_rl.refunds) == 1
    assert spy_rl.refunds[0][1] == 30

    # Single request_logs row with retries=1 and exact successful cost
    assert len(log_writer.entries) == 1
    log = log_writer.entries[0]
    assert log.status_code == 200
    assert log.retries == 1
    assert log.prompt_tokens == 12
    assert log.completion_tokens == 18
    # (12*10 + 18*20) / 1e6 = 0.00048
    assert log.cost_usd == Decimal("0.0004800000")

    # Metrics: 1 request total, 1 retry, exact token counts (no double counting)
    assert (
        _sample_value(
            m_text,
            "gw_requests_total",
            {"status": "200", "cache": "BYPASS", "provider": "mock", "model": "fast"},
        )
        == 1.0
    )
    assert _sample_value(m_text, "gw_retries_total", {"provider": "mock", "reason": "5xx"}) == 1.0
    assert (
        _sample_value(m_text, "gw_tokens_total", {"direction": "prompt", "model": "fast"}) == 12.0
    )
    assert (
        _sample_value(m_text, "gw_tokens_total", {"direction": "completion", "model": "fast"})
        == 18.0
    )


async def test_exhausting_retries_returns_502_logs_retries_and_refunds_once() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"error": {"message": "persistent 500"}})

    spy_rl = _SpyRateLimiter()
    app, client, log_writer, _m, sleeps = _make_gateway(
        handler=handler,
        rng_val=0.5,
        rate_limiter=spy_rl,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 502
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        await client.aclose()

    assert attempts == 3  # 1 primary + 2 retries
    # Exponential full jitter bounds: attempt 0 -> 0.5*0.4=0.2, attempt 1 -> 0.5*0.8=0.4
    assert sleeps == [pytest.approx(0.2), pytest.approx(0.4)]
    assert spy_rl.admissions == 1
    assert len(spy_rl.refunds) == 1
    assert spy_rl.refunds[0][1] == 0
    assert len(log_writer.entries) == 1
    assert log_writer.entries[0].status_code == 502
    assert log_writer.entries[0].retries == 2
    assert _sample_value(m_text, "gw_retries_total", {"provider": "mock", "reason": "5xx"}) == 2.0
    assert (
        _sample_value(
            m_text,
            "gw_requests_total",
            {"status": "502", "cache": "BYPASS", "provider": "mock", "model": "fast"},
        )
        == 1.0
    )


async def test_retry_after_honoured_and_capped_by_configured_max() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "4"},
                json={"error": {"message": "rate limited"}},
            )
        if attempts == 2:
            return httpx.Response(
                429,
                headers={"Retry-After": "120"},
                json={"error": {"message": "rate limited hard"}},
            )
        return httpx.Response(200, json=_ok_payload())

    clock = FakeClock()
    cfg = Settings(
        _env_file=None,
        admin_token="retry-unit-admin-secret",
        upstream_max_retries=2,
        upstream_retry_after_max_seconds=9.0,
        upstream_total_timeout_seconds=60.0,
    )
    app, client, log_writer, _m, sleeps = _make_gateway(handler=handler, settings=cfg, clock=clock)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        await client.aclose()

    assert attempts == 3
    # First 429 waited exact Retry-After=4s; second waited min(120s, retry_after_max=9s)=9s
    assert sleeps == [pytest.approx(4.0), pytest.approx(9.0)]
    assert clock.now == pytest.approx(113.0)
    assert log_writer.entries[0].retries == 2
    assert _sample_value(m_text, "gw_retries_total", {"provider": "mock", "reason": "429"}) == 2.0
    # Also sanity-check HTTP-date Retry-After parsing
    assert parse_retry_after("Tue, 15 Dec 2026 12:00:10 GMT", now_epoch=1797336000.0) == 10.0


async def test_deadline_reached_mid_backoff_returns_504_and_never_sleeps_past_deadline() -> None:
    attempts = 0
    clock = FakeClock(initial=100.0)

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        clock.advance(4.0)  # Attempt consumes 4s out of 6s total deadline -> 2s remaining
        return httpx.Response(
            429,
            headers={"Retry-After": "10"},  # Wants 10s, capped max is 30s, remaining is only 2s!
            json={"error": {"message": "slow down"}},
        )

    cfg = Settings(
        _env_file=None,
        admin_token="retry-unit-admin-secret",
        upstream_max_retries=2,
        upstream_total_timeout_seconds=6.0,
        upstream_retry_after_max_seconds=30.0,
    )
    app, client, log_writer, _m, sleeps = _make_gateway(handler=handler, settings=cfg, clock=clock)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 504
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        await client.aclose()

    # Sleep was clamped to remaining deadline (2.0s), never slept 10s past deadline, and stopped
    assert attempts == 1
    assert sleeps == [pytest.approx(2.0)]
    assert clock.now == pytest.approx(106.0)
    assert len(log_writer.entries) == 1
    assert log_writer.entries[0].status_code == 504
    assert log_writer.entries[0].retries == 1
    assert _sample_value(m_text, "gw_timeouts_total", {"type": "total"}) == 1.0


@pytest.mark.parametrize("status_code", [400, 401, 403])
async def test_no_retry_on_client_4xx(status_code: int) -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, json={"error": {"message": f"client err {status_code}"}})

    spy_rl = _SpyRateLimiter()
    app, client, log_writer, _m, sleeps = _make_gateway(handler=handler, rate_limiter=spy_rl)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == (400 if status_code == 400 else 502)
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        await client.aclose()

    assert attempts == 1
    assert sleeps == []
    assert spy_rl.refunds[0][1] == 0
    assert log_writer.entries[0].retries == 0
    assert _sample_value(m_text, "gw_retries_total", {"provider": "mock", "reason": "5xx"}) == 0.0
    assert _sample_value(m_text, "gw_retries_total", {"provider": "mock", "reason": "429"}) == 0.0


async def test_connect_and_ttft_timeouts_increment_typed_timeout_metrics_and_retry() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectTimeout("connect timed out")
        if attempts == 2:
            raise httpx.ReadTimeout("ttft timed out")
        sse = (
            b'data: {"id":"ttft1","object":"chat.completion.chunk","created":1,'
            b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"ok"},'
            b'"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse)

    app, client, log_writer, _m, sleeps = _make_gateway(handler=handler, rng_val=0.5)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        await client.aclose()

    assert attempts == 3
    assert len(sleeps) == 2
    assert log_writer.entries[0].retries == 2
    assert _sample_value(m_text, "gw_timeouts_total", {"type": "connect"}) == 1.0
    assert _sample_value(m_text, "gw_timeouts_total", {"type": "ttft"}) == 1.0
    assert (
        _sample_value(m_text, "gw_retries_total", {"provider": "mock", "reason": "timeout"}) == 2.0
    )


async def test_streaming_retries_before_first_byte_and_never_retries_after_first_chunk() -> None:
    # 1. Pre-first-byte failure (TTFT ReadTimeout on attempt 1) -> retried & succeeds on attempt 2
    pre_attempts = 0

    def pre_fail_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal pre_attempts
        pre_attempts += 1
        if pre_attempts == 1:
            raise httpx.ReadTimeout("no first byte before TTFT")
        sse = (
            b'data: {"id":"s1","object":"chat.completion.chunk","created":1,"model":"mock-small",'
            b'"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse)

    app1, c1, logs1, _m1, sleeps1 = _make_gateway(handler=pre_fail_handler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            assert b"hello" in resp.content
    finally:
        await c1.aclose()

    assert pre_attempts == 2
    assert len(sleeps1) == 1
    assert logs1.entries[0].retries == 1

    # 2. Failure AFTER first chunk -> must NEVER retry, must emit SSE error event & [DONE]
    post_attempts = 0

    class FailAfterFirstChunk(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"s2","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"chunk1"},'
                b'"finish_reason":null}]}\n\n'
            )
            raise httpx.ReadError("broken pipe mid-stream")

    def post_fail_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal post_attempts
        post_attempts += 1
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=FailAfterFirstChunk(),
        )

    spy_rl = _SpyRateLimiter()
    app2, c2, logs2, _m2, sleeps2 = _make_gateway(handler=post_fail_handler, rate_limiter=spy_rl)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://gw.test"
        ) as api:
            resp2 = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert resp2.status_code == 200
            assert b"chunk1" in resp2.content
            assert b"stream_interrupted" in resp2.content
            assert b"[DONE]" in resp2.content
    finally:
        await c2.aclose()

    assert post_attempts == 1
    assert sleeps2 == []
    assert logs2.entries[0].retries == 0
    assert len(spy_rl.refunds) == 1


async def test_streaming_idle_timeout_mid_stream_terminates_without_retry() -> None:
    attempts = 0
    closed = False
    hang_gate = asyncio.Event()

    class IdleMidStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"s3","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"part1"},'
                b'"finish_reason":null}]}\n\n'
            )
            await hang_gate.wait()

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=IdleMidStream(),
        )

    cfg = Settings(
        _env_file=None,
        admin_token="retry-unit-admin-secret",
        upstream_stream_idle_timeout_seconds=0.04,
        upstream_total_timeout_seconds=10.0,
    )
    app, client, logs, _m, sleeps = _make_gateway(handler=handler, settings=cfg)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert resp.status_code == 200
            assert b"part1" in resp.content
            assert b"stream_interrupted" in resp.content
            assert b"[DONE]" in resp.content
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        hang_gate.set()
        await client.aclose()

    assert attempts == 1
    assert sleeps == []
    assert closed is True
    assert logs.entries[0].retries == 0
    assert _sample_value(m_text, "gw_timeouts_total", {"type": "idle"}) == 1.0


async def test_client_disconnect_during_backoff_cancels_and_refunds_once() -> None:
    attempts = 0
    spy_rl = _SpyRateLimiter(tpm_limit=1000)
    clock = FakeClock()
    receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, json={"error": {"message": "retryable"}})

    async def disconnect_during_sleep(_delay: float) -> None:
        # Simulate downstream TCP disconnect mid-backoff sleep.
        await receive_queue.put({"type": "http.disconnect"})
        await asyncio.Event().wait()

    app, client, logs, _m, sleeps = _make_gateway(
        handler=handler,
        clock=clock,
        on_sleep=disconnect_during_sleep,
        rate_limiter=spy_rl,
    )

    body = json.dumps(
        {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50}
    ).encode()
    await receive_queue.put({"type": "http.request", "body": body, "more_body": False})
    send_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        return await receive_queue.get()

    async def send(msg: dict[str, Any]) -> None:
        await send_queue.put(msg)

    scope = {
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
    try:
        await asyncio.wait_for(app(scope, receive, send), timeout=2.0)
        start_msg = await send_queue.get()
        assert start_msg["status"] == 499
    finally:
        await client.aclose()

    assert attempts == 1  # Never started attempt 2 after mid-backoff disconnect
    assert len(sleeps) == 1
    assert spy_rl.admissions == 1
    assert len(spy_rl.refunds) == 1
    assert spy_rl.refunds[0][1] == 0
    assert len(logs.entries) == 1
    assert logs.entries[0].status_code == 499
    assert logs.entries[0].retries == 1
    assert logs.entries[0].error_type == "client_disconnected"


async def test_retry_budget_prevents_retry_storms_and_records_exhausted_metric() -> None:
    attempts = 0
    clock = FakeClock()

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(502, json={"error": {"message": "down"}})

    budget = ProviderRetryBudget(ratio=0.20, window_seconds=60.0, min_allowance=2, clock=clock)
    # Seed 10 recent requests with 2 retries already consumed (20% full!)
    for _ in range(10):
        budget.record_request("mock")
    assert budget.try_consume_retry("mock") is True
    assert budget.try_consume_retry("mock") is True

    app, client, logs, _m, sleeps = _make_gateway(handler=handler, clock=clock, retry_budget=budget)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 502
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        await client.aclose()

    # Budget is full (2 retries / 11 requests -> floor(2.2)=2 already used) -> 0 retries!
    assert attempts == 1
    assert sleeps == []
    assert logs.entries[0].retries == 0
    assert _sample_value(m_text, "gw_retry_budget_exhausted_total", {"provider": "mock"}) == 1.0

    # Window slides cleanly after 61s on FakeClock and per-provider isolation holds
    assert budget.try_consume_retry("other") is True
    clock.advance(61.0)
    assert budget.stats("mock") == (0, 0)


async def test_cache_hits_never_reach_provider_or_retry_or_consume_budget() -> None:
    attempts = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(200, json=_ok_payload(content="cached response"))

    clock = FakeClock()
    budget = ProviderRetryBudget(ratio=0.20, window_seconds=60.0, min_allowance=2, clock=clock)
    fake_redis = _InMemoryVectorSearchRedis()
    embedder = DeterministicFakeEmbedder(
        vector_map={
            "What is TTL eviction?": [1.0] + [0.0] * 383,
            "Explain TTL eviction": [0.99] + [0.14] + [0.0] * 382,
        },
        loaded=True,
    )
    sem_cache = SemanticCache(embedder=embedder, threshold=0.92, enabled=True)
    await sem_cache.ensure_index(fake_redis)  # type: ignore[arg-type]

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    models_cfg = ModelsConfig(
        aliases={
            "fast": AliasConfig(
                candidates=[CandidateConfig(provider="mock", model="mock-small")]
            )
        }
    )
    app = create_app(
        settings=Settings(_env_file=None, admin_token="retry-unit-admin-secret"),
        models_config=models_cfg,
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        exact_cache=ExactCache(),
        semantic_cache=sem_cache,
        retry_budget=budget,
        retry_clock=clock,
    )
    key = _test_key()
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            r1 = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "What is TTL eviction?"}],
                    "temperature": 0.0,
                },
            )
            assert r1.headers["X-GW-Cache"] == "MISS"

            r_exact = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "What is TTL eviction?"}],
                    "temperature": 0.0,
                },
            )
            assert r_exact.headers["X-GW-Cache"] == "HIT-EXACT"

            r_sem = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "Explain TTL eviction"}],
                    "temperature": 0.0,
                },
            )
            assert r_sem.headers["X-GW-Cache"] == "HIT-SEMANTIC"
    finally:
        await http_client.aclose()

    assert attempts == 1
    assert budget.stats("mock") == (1, 0)


async def test_non_streaming_read_timeout_uses_remaining_deadline_not_ttft_limit() -> None:
    observed_timeouts: list[dict[str, float] | None] = []
    attempts = 0

    async def delayed_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        observed_timeouts.append(req.extensions.get("timeout"))
        # Sleep longer than TTFT (0.03s) but shorter than total deadline (1.5s)
        await asyncio.sleep(0.08)
        return httpx.Response(200, json=_ok_payload(content="slow-complete"))

    cfg = Settings(
        _env_file=None,
        admin_token="retry-unit-admin-secret",
        upstream_connect_timeout_seconds=0.5,
        upstream_ttft_timeout_seconds=0.03,
        upstream_total_timeout_seconds=1.5,
        upstream_max_retries=2,
    )
    app, client, logs, _m, sleeps = _make_gateway(handler=delayed_handler, settings=cfg)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "slow nonstream"}]},
            )
            assert resp.status_code == 200
            assert resp.json()["choices"][0]["message"]["content"] == "slow-complete"
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-unit-admin-secret"},
                )
            ).text
    finally:
        await client.aclose()

    assert attempts == 1
    assert sleeps == []
    assert observed_timeouts[0] is not None
    # Non-streaming read timeout must equal remaining total deadline (1.5s), NOT TTFT (0.03s)
    assert observed_timeouts[0]["read"] == pytest.approx(1.5)
    assert observed_timeouts[0]["connect"] == pytest.approx(0.5)
    assert logs.entries[0].retries == 0
    assert _sample_value(m_text, "gw_timeouts_total", {"type": "ttft"}) == 0.0
    assert _sample_value(m_text, "gw_timeouts_total", {"type": "total"}) == 0.0

