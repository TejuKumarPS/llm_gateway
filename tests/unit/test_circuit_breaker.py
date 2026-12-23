"""Unit tests for S19 circuit breaker, fail-open Redis backoff, accounting, and admin guards."""

import inspect
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import FastAPI
from prometheus_client.parser import text_string_to_metric_families
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import (
    AliasConfig,
    CandidateConfig,
    ModelsConfig,
    ProviderConfig,
    Settings,
)
from app.core.redis_backoff import RedisBackoff
from app.main import create_app
from app.metrics import GatewayMetrics
from app.pipeline.cache import ExactCache
from app.pipeline.circuit_breaker import CircuitAcquireDecision, CircuitBreaker
from app.pipeline.ratelimit import RPMRateLimiter
from app.pipeline.retry import ProviderRetryBudget
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app
from tests.unit.test_cache import _InMemoryExactCacheRedis as ExactFakeRedis
from tests.unit.test_retry import FakeClock, _ListLogWriter, _SpyRateLimiter


def _ok_completion(*, content: str = "s19-ok") -> dict[str, Any]:
    return {
        "id": "chatcmpl-s19",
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
        "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
    }


def _test_key() -> AuthenticatedKey:
    return AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000919"),
        name="s19-key",
        key_prefix="gw_live_s19",
        rpm_limit=0,
        tpm_limit=1000,
        daily_budget_usd=None,
        cache_namespace="s19-ns",
        is_active=True,
    )


def _dual_models() -> ModelsConfig:
    return ModelsConfig(
        providers={
            "mock": ProviderConfig(supports_stream_usage=True),
            "mock_b": ProviderConfig(supports_stream_usage=True),
        },
        aliases={
            "fast": AliasConfig(
                candidates=[
                    CandidateConfig(provider="mock", model="mock-small"),
                    CandidateConfig(provider="mock_b", model="mock-small"),
                ]
            )
        },
    )


def _tri_models() -> ModelsConfig:
    return ModelsConfig(
        providers={
            "mock": ProviderConfig(supports_stream_usage=True),
            "mock_b": ProviderConfig(supports_stream_usage=True),
            "openai": ProviderConfig(supports_stream_usage=True),
        },
        aliases={
            "fast": AliasConfig(
                candidates=[
                    CandidateConfig(provider="mock", model="mock-small"),
                    CandidateConfig(provider="mock_b", model="mock-small"),
                    CandidateConfig(provider="openai", model="gpt-4o-mini"),
                ]
            )
        },
    )


def _sample_value(
    metrics_text: str, metric_name: str, labels: dict[str, str] | None = None
) -> float:
    families = {f.name: f for f in text_string_to_metric_families(metrics_text)}
    base = metric_name.removesuffix("_total").removesuffix("_count").removesuffix("_sum")
    family = families.get(metric_name) or families.get(base)
    if family is None:
        return 0.0
    target = labels or {}
    for sample in family.samples:
        if sample.name == metric_name and sample.labels == target:
            return float(sample.value)
    return 0.0


def _make_app(
    *,
    handler: Any,
    breaker: CircuitBreaker | None = None,
    models_config: ModelsConfig | None = None,
    settings: Settings | None = None,
    redis_client: Any = None,
    exact_cache: ExactCache | None = None,
    rate_limiter: RPMRateLimiter | None = None,
) -> tuple[FastAPI, httpx.AsyncClient, _ListLogWriter, GatewayMetrics, FakeClock]:
    clock = FakeClock()

    async def instant_sleep(delay: float) -> None:
        clock.advance(delay)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    log_writer = _ListLogWriter()
    metrics = (
        breaker.metrics
        if (breaker is not None and breaker.metrics is not None)
        else GatewayMetrics()
    )
    cfg = settings or Settings(
        _env_file=None,
        admin_token="s19-admin-secret-token",
        openai_api_key="sk-test",
        upstream_max_retries=2,
        upstream_retry_base_delay_seconds=0.1,
        upstream_retry_max_delay_seconds=1.0,
        upstream_candidate_timeout_seconds=10.0,
        upstream_total_timeout_seconds=60.0,
        max_total_attempts=4,
    )
    if breaker is not None and breaker.metrics is None:
        breaker.metrics = metrics
    app = create_app(
        settings=cfg,
        models_config=models_config or _dual_models(),
        http_client=http_client,
        redis_client=redis_client,
        log_writer=log_writer,  # type: ignore[arg-type]
        metrics=metrics,
        exact_cache=exact_cache,
        circuit_breaker=breaker,
        retry_budget=ProviderRetryBudget(ratio=0.5, min_allowance=5, clock=clock),
        retry_clock=clock,
        retry_sleep=instant_sleep,
        retry_rng=lambda: 0.5,
    )
    app.state.rate_limiter = rate_limiter or _SpyRateLimiter()
    app.dependency_overrides[require_api_key] = _test_key
    return app, http_client, log_writer, metrics, clock


async def test_should_skip_candidate_is_async_and_mock_hang_sequence() -> None:
    breaker = CircuitBreaker(enabled=True)
    assert inspect.iscoroutinefunction(breaker.should_skip_candidate)
    assert await breaker.should_skip_candidate(
        CandidateConfig(provider="mock", model="mock-small")
    ) is False

    mock_app = create_mock_app(
        MockSettings(
            hang_seconds=0.05,
            error_sequence="hang,ok",
            output_tokens=4,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app), base_url="http://mock.test"
    ) as client:
        r1 = await client.post(
            "/v1/chat/completions",
            json={"model": "mock-small", "messages": [{"role": "user", "content": "hi"}]},
        )
        r2 = await client.post(
            "/v1/chat/completions",
            json={"model": "mock-small", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r1.status_code == 200
    assert r2.status_code == 200


async def test_redis_down_fails_open_with_backoff_and_no_extra_latency() -> None:
    class _BrokenScriptRedis:
        def __init__(self) -> None:
            self.calls = 0

        def register_script(self, _src: str) -> Any:
            outer = self

            async def _run(**_kwargs: Any) -> Any:
                outer.calls += 1
                raise RedisConnectionError("redis down")

            return _run

    broken_redis = _BrokenScriptRedis()
    clock = FakeClock()
    backoff = RedisBackoff(backoff_seconds=5.0, clock=clock)
    metrics = GatewayMetrics()
    breaker = CircuitBreaker(
        enabled=True,
        redis_client=broken_redis,
        redis_backoff=backoff,
        metrics=metrics,
    )
    cand = CandidateConfig(provider="mock", model="mock-small")

    d1 = await breaker.acquire_candidate(cand)
    assert d1.skip is False
    assert d1.state == "closed"
    assert broken_redis.calls == 1

    # During active backoff, subsequent calls do NOT hit Redis at all.
    d2 = await breaker.acquire_candidate(cand)
    d3 = await breaker.acquire_candidate(cand)
    assert d2.skip is False
    assert d3.skip is False
    assert broken_redis.calls == 1
    assert await breaker.peek_will_skip(cand) is False
    assert broken_redis.calls == 1

    # Verify gw_circuit_redis_errors_total incremented and gw_circuit_state=0.
    app, http_client, _, _, _ = _make_app(
        handler=lambda _r: httpx.Response(200, json=_ok_completion()), breaker=breaker
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            scrape = await client.get(
                "/metrics", headers={"Authorization": "Bearer s19-admin-secret-token"}
            )
    finally:
        await http_client.aclose()

    assert _sample_value(scrape.text, "gw_circuit_redis_errors_total") >= 3.0
    assert (
        _sample_value(
            scrape.text, "gw_circuit_state", {"provider": "mock", "model": "mock-small"}
        )
        == 0.0
    )

    # After backoff window elapses, breaker tries Redis again cleanly.
    clock.advance(6.0)
    await breaker.acquire_candidate(cand)
    assert broken_redis.calls == 2


async def test_all_circuits_open_returns_503_with_shortest_retry_after_and_accounting() -> None:
    class _AllOpenBreaker(CircuitBreaker):
        def __init__(self) -> None:
            super().__init__(enabled=True)
            self.recorded: list[tuple[str, bool]] = []

        async def acquire_candidate(self, candidate: CandidateConfig) -> CircuitAcquireDecision:
            rem = 18.4 if candidate.provider == "mock" else 6.2
            if self.metrics is not None:
                self.metrics.record_circuit_state(
                    provider=candidate.provider, model=candidate.model, state="open"
                )
                self.metrics.record_circuit_skipped(
                    provider=candidate.provider, model=candidate.model
                )
            return CircuitAcquireDecision(
                skip=True, state="open", remaining_open_seconds=rem
            )

        async def peek_will_skip(self, candidate: CandidateConfig) -> bool:
            del candidate
            return True

    breaker = _AllOpenBreaker()
    spy_rl = _SpyRateLimiter()
    upstream_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(200, json=_ok_completion())

    app, http_client, log_writer, _, _ = _make_app(
        handler=handler, breaker=breaker, rate_limiter=spy_rl
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "max_tokens": 50,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            scrape = await client.get(
                "/metrics", headers={"Authorization": "Bearer s19-admin-secret-token"}
            )
    finally:
        await http_client.aclose()

    assert resp.status_code == 503
    assert resp.headers["Retry-After"] == "7"  # ceil(min(18.4, 6.2))
    body = resp.json()
    assert body == {
        "error": {
            "message": "All upstream providers unavailable",
            "type": "service_unavailable_error",
            "code": "circuit_open",
            "param": None,
        }
    }
    raw_text = resp.text.lower()
    for forbidden in ("mock", "mock_b", "mock-small", "fast", "both down", "sk-"):
        assert forbidden not in raw_text
    assert upstream_calls == 0

    # TPM reserved once and refunded once with actual_tokens=0
    assert len(spy_rl.refunds) == 1
    assert spy_rl.refunds[0][0] > 0 and spy_rl.refunds[0][1] == 0
    # Single request_logs entry with 503 circuit_open and attempted_candidates=0
    assert len(log_writer.entries) == 1
    row = log_writer.entries[0]
    assert row.status_code == 503
    assert row.error_type == "circuit_open"
    assert row.attempted_candidates == 0
    assert row.resolved_provider is None
    assert (
        _sample_value(
            scrape.text,
            "gw_requests_total",
            {"status": "503", "cache": "BYPASS", "provider": "none", "model": "fast"},
        )
        == 1.0
    )


async def test_x_gw_fallback_off_returns_503_when_primary_open() -> None:
    class _PrimaryOpenBreaker(CircuitBreaker):
        async def acquire_candidate(self, candidate: CandidateConfig) -> CircuitAcquireDecision:
            if candidate.provider == "mock":
                return CircuitAcquireDecision(
                    skip=True, state="open", remaining_open_seconds=0.3
                )
            return CircuitAcquireDecision(skip=False, state="closed")

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(200, json=_ok_completion())

    app, http_client, log_writer, _, _ = _make_app(
        handler=handler, breaker=_PrimaryOpenBreaker(enabled=True)
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Fallback": "off"},
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        await http_client.aclose()

    assert resp.status_code == 503
    assert resp.headers["Retry-After"] == "1"  # Minimum 1 second
    assert resp.json()["error"]["code"] == "circuit_open"
    assert calls == []
    assert len(log_writer.entries) == 1
    assert log_writer.entries[0].attempted_candidates == 0


async def test_skipped_candidate_does_not_reduce_attempt_budget_for_active_candidates() -> None:
    """With [mock, mock_b, openai] and mock_b open, mock keeps 3 attempts (not capped to 2)."""

    class _MiddleSkippedBreaker(CircuitBreaker):
        def __init__(self) -> None:
            super().__init__(enabled=True)
            self.outcomes: list[tuple[str, bool]] = []

        async def acquire_candidate(self, candidate: CandidateConfig) -> CircuitAcquireDecision:
            if candidate.provider == "mock_b":
                return CircuitAcquireDecision(skip=True, state="open", remaining_open_seconds=5.0)
            return CircuitAcquireDecision(skip=False, state="closed")

        async def peek_will_skip(self, candidate: CandidateConfig) -> bool:
            return candidate.provider == "mock_b"

        async def record_attempt_result(
            self, candidate: CandidateConfig, *, is_failure: bool, probe_token: str = ""
        ) -> None:
            del probe_token
            self.outcomes.append((candidate.provider, is_failure))

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "mock-llm" and calls.count("mock-llm") < 3:
            return httpx.Response(503, json={"error": {"message": "transient"}})
        return httpx.Response(200, json=_ok_completion(content="mock-3rd-ok"))

    breaker = _MiddleSkippedBreaker()
    app, http_client, _, _, _ = _make_app(
        handler=handler, breaker=breaker, models_config=_tri_models()
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        await http_client.aclose()

    assert resp.status_code == 200
    assert calls == ["mock-llm", "mock-llm", "mock-llm"]
    assert breaker.outcomes == [("mock", True), ("mock", True), ("mock", False)]


async def test_probe_is_single_attempt_no_retry_and_falls_back_on_failure() -> None:
    class _HalfOpenBreaker(CircuitBreaker):
        def __init__(self) -> None:
            super().__init__(enabled=True)
            self.recorded: list[tuple[str, bool, str]] = []

        async def acquire_candidate(self, candidate: CandidateConfig) -> CircuitAcquireDecision:
            if candidate.provider == "mock":
                return CircuitAcquireDecision(
                    skip=False, state="half_open", is_probe=True, probe_token="tok-1"
                )
            return CircuitAcquireDecision(skip=False, state="closed")

        async def peek_will_skip(self, _candidate: CandidateConfig) -> bool:
            return False

        async def record_attempt_result(
            self, candidate: CandidateConfig, *, is_failure: bool, probe_token: str = ""
        ) -> None:
            self.recorded.append((candidate.provider, is_failure, probe_token))

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "mock-llm":
            return httpx.Response(503, json={"error": {"message": "still unhealthy"}})
        return httpx.Response(200, json=_ok_completion(content="mock-b-answered"))

    breaker = _HalfOpenBreaker()
    app, http_client, _, _, _ = _make_app(handler=handler, breaker=breaker)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        await http_client.aclose()

    assert resp.status_code == 200
    assert resp.headers["X-GW-Provider"] == "mock_b"
    assert calls == ["mock-llm", "mock-llm-b"]  # Strictly 1 probe attempt (0 retries on mock)
    assert breaker.recorded == [("mock", True, "tok-1"), ("mock_b", False, "")]


async def test_streaming_post_first_byte_error_and_clean_done_outcomes() -> None:
    class _SpyBreaker(CircuitBreaker):
        def __init__(self) -> None:
            super().__init__(enabled=True)
            self.outcomes: list[tuple[str, bool, str]] = []

        async def acquire_candidate(self, candidate: CandidateConfig) -> CircuitAcquireDecision:
            return CircuitAcquireDecision(
                skip=False,
                state="half_open" if candidate.provider == "mock" else "closed",
                is_probe=candidate.provider == "mock",
                probe_token="probe-stream" if candidate.provider == "mock" else "",
            )

        async def record_attempt_result(
            self, candidate: CandidateConfig, *, is_failure: bool, probe_token: str = ""
        ) -> None:
            self.outcomes.append((candidate.provider, is_failure, probe_token))

    mode = "broken"

    class _GenStream(httpx.AsyncByteStream):
        def __init__(self, gen_fn: Any) -> None:
            self._gen_fn = gen_fn

        async def __aiter__(self) -> AsyncIterator[bytes]:
            async for item in self._gen_fn():
                yield item

    class _StreamTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            del request
            if mode == "broken":

                async def _broken() -> AsyncIterator[bytes]:
                    chunk = {
                        "id": "c1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "mock-small",
                        "choices": [
                            {"index": 0, "delta": {"content": "hi"}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n".encode()
                    # Terminates without [DONE] -> post-first-byte missing_done failure

                return httpx.Response(
                    200,
                    stream=_GenStream(_broken),
                    headers={"content-type": "text/event-stream"},
                )

            async def _clean() -> AsyncIterator[bytes]:
                chunk = {
                    "id": "c2",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "mock-small",
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                }
                yield f"data: {json.dumps(chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return httpx.Response(
                200,
                stream=_GenStream(_clean),
                headers={"content-type": "text/event-stream"},
            )

    breaker = _SpyBreaker()
    http_client = httpx.AsyncClient(transport=_StreamTransport())
    app = create_app(
        settings=Settings(_env_file=None, admin_token="s19-admin-secret-token"),
        models_config=_dual_models(),
        http_client=http_client,
        log_writer=_ListLogWriter(),  # type: ignore[arg-type]
        metrics=GatewayMetrics(),
        circuit_breaker=breaker,
    )
    app.state.rate_limiter = _SpyRateLimiter()
    app.dependency_overrides[require_api_key] = _test_key

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            r_broken = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_broken.status_code == 200
            assert "stream_incomplete" in r_broken.text

            mode = "clean"
            r_clean = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_clean.status_code == 200
            assert "[DONE]" in r_clean.text
    finally:
        await http_client.aclose()

    assert breaker.outcomes == [
        ("mock", True, "probe-stream"),
        ("mock", False, "probe-stream"),
    ]


async def test_cache_hits_never_touch_circuit_breaker() -> None:
    class _ForbiddenBreaker(CircuitBreaker):
        async def acquire_candidate(self, _candidate: CandidateConfig) -> CircuitAcquireDecision:
            raise AssertionError("acquire_candidate must not be called on cache hits")

        async def record_attempt_result(
            self, _candidate: CandidateConfig, *, is_failure: bool, probe_token: str = ""
        ) -> None:
            raise AssertionError("record_attempt_result must not be called on cache hits")

    fake_cache_redis = ExactFakeRedis()
    cache = ExactCache(ttl_seconds=60, max_entries=100)
    calls = 0

    def handler(_r: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_ok_completion(content="cached-body"))

    # Warm cache using default breaker first
    app_warm, hc1, _, _, _ = _make_app(
        handler=handler,
        redis_client=fake_cache_redis,
        exact_cache=cache,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_warm), base_url="http://gw.test"
        ) as c1:
            r1 = await c1.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "temperature": 0,
                    "messages": [{"role": "user", "content": "cache-me"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"
    finally:
        await hc1.aclose()

    # Exact hit must never invoke CircuitBreaker
    app_hit, hc2, _, _, _ = _make_app(
        handler=handler,
        breaker=_ForbiddenBreaker(enabled=True),
        redis_client=fake_cache_redis,
        exact_cache=cache,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_hit), base_url="http://gw.test"
        ) as c2:
            r2 = await c2.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "temperature": 0,
                    "messages": [{"role": "user", "content": "cache-me"}],
                },
            )
            assert r2.status_code == 200
            assert r2.headers["X-GW-Cache"] == "HIT-EXACT"
            assert calls == 1
    finally:
        await hc2.aclose()


async def test_admin_circuits_auth_and_unknown_404_without_echoing_input() -> None:
    app, http_client, _, _, _ = _make_app(
        handler=lambda _r: httpx.Response(200, json=_ok_completion())
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            unauth_get = await client.get("/admin/circuits")
            wrong_get = await client.get(
                "/admin/circuits", headers={"Authorization": "Bearer wrong"}
            )
            unauth_post = await client.post("/admin/circuits/mock/mock-small/reset")
            ok_get = await client.get(
                "/admin/circuits", headers={"Authorization": "Bearer s19-admin-secret-token"}
            )
            secret_probe_input = "evil-unknown-provider-xyz"
            not_found_res = await client.post(
                f"/admin/circuits/{secret_probe_input}/fake-model/reset",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
    finally:
        await http_client.aclose()

    assert unauth_get.status_code == 401
    assert wrong_get.status_code == 401
    assert unauth_post.status_code == 401
    assert ok_get.status_code == 200
    payload = ok_get.json()
    assert payload["enabled"] is True
    assert len(payload["circuits"]) == 2
    assert not_found_res.status_code == 404
    assert secret_probe_input not in not_found_res.text
    assert "fake-model" not in not_found_res.text


def test_key_ttl_always_exceeds_open_plus_probe_plus_window_refill() -> None:
    """`gw:cb` TTL must strictly exceed open + probe_timeout + window refill time."""
    for params in [
        {},
        {
            "open_seconds": 30.0,
            "probe_timeout_seconds": 10.0,
            "window_size": 20,
            "window_attempt_timeout_seconds": 25.0,
        },
        {
            "open_seconds": 2000.0,
            "probe_timeout_seconds": 500.0,
            "window_size": 100,
            "window_attempt_timeout_seconds": 30.0,
        },
        {
            "open_seconds": 86400.0,
            "probe_timeout_seconds": 120.0,
            "window_size": 50,
            "window_attempt_timeout_seconds": 60.0,
        },
    ]:
        breaker = CircuitBreaker(**params)
        min_required = (
            breaker.open_seconds
            + breaker.probe_timeout_seconds
            + breaker.window_refill_seconds
        )
        assert breaker.key_ttl_seconds > min_required

