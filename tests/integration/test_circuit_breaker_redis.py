"""Real-Redis integration tests for S19 circuit breaker and dual-mock hanging failover."""

import asyncio
import time
import uuid
from typing import Any

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import (
    AliasConfig,
    CandidateConfig,
    ModelsConfig,
    ProviderConfig,
    Settings,
)
from app.main import create_app
from app.metrics import GatewayMetrics
from app.pipeline.cache import ExactCache
from app.pipeline.circuit_breaker import CircuitBreaker, circuit_redis_key
from app.pipeline.ratelimit import RPMRateLimiter
from app.pipeline.retry import ProviderRetryBudget
from app.pipeline.semantic_cache import (
    DeterministicFakeEmbedder,
    SemanticCache,
    SemanticLookupResult,
)
from app.providers import build_provider
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app
from tests.unit.test_retry import _ListLogWriter, _SpyRateLimiter

pytestmark = pytest.mark.asyncio


def _ok_json(content: str = "ok") -> dict[str, Any]:
    return {
        "id": "chatcmpl-s19-redis",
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
        "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
    }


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


def _test_key(*, tpm_limit: int = 1000) -> AuthenticatedKey:
    return AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000920"),
        name="s19-redis-key",
        key_prefix="gw_live_s19r",
        rpm_limit=0,
        tpm_limit=tpm_limit,
        daily_budget_usd=None,
        cache_namespace="s19-redis-ns",
        is_active=True,
    )


def _build_redis_gateway(
    *,
    real_redis: Redis,
    handler: Any = None,
    transport: httpx.AsyncBaseTransport | None = None,
    failure_threshold: int = 5,
    error_rate_threshold: float = 0.5,
    window_size: int = 20,
    min_samples: int = 10,
    open_seconds: float = 0.8,
    probe_timeout_seconds: float = 2.0,
    max_retries: int = 0,
    candidate_timeout_seconds: float = 5.0,
    use_real_rate_limiter: bool = False,
    tpm_limit: int = 1000,
) -> tuple[Any, httpx.AsyncClient, _ListLogWriter, GatewayMetrics]:
    http_client = httpx.AsyncClient(
        transport=transport or httpx.MockTransport(handler)
    )
    log_writer = _ListLogWriter()
    metrics = GatewayMetrics()
    cfg = Settings(
        _env_file=None,
        admin_token="s19-admin-secret-token",
        upstream_connect_timeout_seconds=2.0,
        upstream_ttft_timeout_seconds=2.0,
        upstream_candidate_timeout_seconds=candidate_timeout_seconds,
        upstream_total_timeout_seconds=30.0,
        upstream_max_retries=max_retries,
        upstream_retry_base_delay_seconds=0.0,
        upstream_retry_max_delay_seconds=0.01,
        max_total_attempts=4,
        circuit_enabled=True,
        circuit_failure_threshold=failure_threshold,
        circuit_error_rate_threshold=error_rate_threshold,
        circuit_window_size=window_size,
        circuit_min_samples=min_samples,
        circuit_open_seconds=open_seconds,
        circuit_probe_timeout_seconds=probe_timeout_seconds,
    )
    app = create_app(
        settings=cfg,
        models_config=_dual_models(),
        http_client=http_client,
        redis_client=real_redis,
        log_writer=log_writer,  # type: ignore[arg-type]
        metrics=metrics,
        retry_budget=ProviderRetryBudget(ratio=1.0, min_allowance=20),
    )
    if not use_real_rate_limiter:
        app.state.rate_limiter = _SpyRateLimiter()
    else:
        app.state.rate_limiter = RPMRateLimiter()
    app.dependency_overrides[require_api_key] = lambda: _test_key(tpm_limit=tpm_limit)
    return app, http_client, log_writer, metrics


async def test_consecutive_failures_open_circuit_and_fast_fallback_with_ttl(
    real_redis: Redis,
) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "mock-llm":
            return httpx.Response(503, json={"error": {"message": "down"}})
        return httpx.Response(200, json=_ok_json("from-mock-b"))

    app, http_client, log_writer, _ = _build_redis_gateway(
        real_redis=real_redis,
        handler=handler,
        failure_threshold=5,
        open_seconds=1.5,
        max_retries=0,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            # First 5 requests hit primary (fail 503) and fall back to mock_b -> opens circuit
            for _ in range(5):
                r = await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r.status_code == 200
                assert r.headers["X-GW-Provider"] == "mock_b"

            assert calls.count("mock-llm") == 5

            # 6th request skips primary immediately (<20 ms) and goes straight to mock_b
            t0 = time.perf_counter()
            r_fast = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert r_fast.status_code == 200
            assert r_fast.headers["X-GW-Provider"] == "mock_b"
            assert calls.count("mock-llm") == 5
            assert elapsed_ms < 100.0

            scrape = await client.get(
                "/metrics", headers={"Authorization": "Bearer s19-admin-secret-token"}
            )
            circuits = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
    finally:
        await http_client.aclose()

    ttl = await real_redis.ttl(circuit_redis_key("mock", "mock-small"))
    assert ttl > 0
    assert log_writer.entries[-1].attempted_candidates == 1
    assert log_writer.entries[-1].fallback_used is True

    assert (
        _sample_value(
            scrape.text, "gw_circuit_state", {"provider": "mock", "model": "mock-small"}
        )
        == 2.0
    )
    assert (
        _sample_value(
            scrape.text,
            "gw_circuit_skipped_total",
            {"provider": "mock", "model": "mock-small"},
        )
        == 1.0
    )
    assert (
        _sample_value(
            scrape.text,
            "gw_circuit_transitions_total",
            {
                "provider": "mock",
                "model": "mock-small",
                "from_state": "closed",
                "to_state": "open",
            },
        )
        == 1.0
    )
    c_map = {(c["provider"], c["model"]): c for c in circuits.json()["circuits"]}
    assert c_map[("mock", "mock-small")]["state"] == "open"
    assert c_map[("mock", "mock-small")]["open_until"] is not None
    assert c_map[("mock", "mock-small")]["consecutive_failures"] == 5


async def test_error_rate_window_requires_min_samples_and_counts_auth_404(
    real_redis: Redis,
) -> None:
    statuses = [500, 200, 401, 200, 403, 200, 404, 200, 502, 200]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if request.url.host == "mock-llm":
            st = statuses[idx]
            idx += 1
            if st == 200:
                return httpx.Response(200, json=_ok_json("primary"))
            return httpx.Response(st, json={"error": {"message": "fail"}})
        return httpx.Response(200, json=_ok_json("secondary"))

    app, http_client, _, _ = _build_redis_gateway(
        real_redis=real_redis,
        handler=handler,
        failure_threshold=5,
        error_rate_threshold=0.5,
        window_size=20,
        min_samples=10,
        open_seconds=2.0,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            # First failure (1 of 1) must NOT open circuit.
            await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            c1 = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert c1.json()["circuits"][0]["state"] == "closed"

            # 8 more requests -> 9 samples (5 fails, 4 ok), still < min_samples=10 -> closed!
            for _ in range(8):
                await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                )
            c9 = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert c9.json()["circuits"][0]["state"] == "closed"

            # 10th request succeeds -> samples=10, 5 failures = 50% -> opens circuit!
            await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            c10 = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert c10.json()["circuits"][0]["state"] == "open"
            assert c10.json()["circuits"][0]["error_rate"] == 0.5
    finally:
        await http_client.aclose()


async def test_half_open_probe_recovery_and_failure_reopen(real_redis: Redis) -> None:
    primary_status = 503
    primary_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal primary_calls
        if request.url.host == "mock-llm":
            primary_calls += 1
            if primary_status == 200:
                return httpx.Response(200, json=_ok_json("primary-recovered"))
            return httpx.Response(primary_status, json={"error": {"message": "fail"}})
        return httpx.Response(200, json=_ok_json("mock-b-ok"))

    app, http_client, _, _ = _build_redis_gateway(
        real_redis=real_redis,
        handler=handler,
        failure_threshold=3,
        min_samples=10,
        open_seconds=0.5,
        max_retries=2,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            # 1 request with max_retries=2 (3 attempts) contributes 3 failures, opening circuit!
            r1 = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Provider"] == "mock_b"
            assert primary_calls == 3

            await asyncio.sleep(0.6)

            # Half-open failed probe: strictly 1 primary attempt (0 retries), falls back to mock_b
            calls_before = primary_calls
            r_probe_fail = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_probe_fail.status_code == 200
            assert r_probe_fail.headers["X-GW-Provider"] == "mock_b"
            assert primary_calls - calls_before == 1

            c_reopen = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert c_reopen.json()["circuits"][0]["state"] == "open"

            # Wait past fresh open period, recover primary, probe succeeds -> closed & reset
            await asyncio.sleep(0.6)
            primary_status = 200
            r_probe_ok = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_probe_ok.status_code == 200
            assert r_probe_ok.headers["X-GW-Provider"] == "mock"

            c_closed = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert c_closed.json()["circuits"][0]["state"] == "closed"
            assert c_closed.json()["circuits"][0]["consecutive_failures"] == 0
            assert c_closed.json()["circuits"][0]["error_rate"] == 0.0

            scrape = await client.get(
                "/metrics", headers={"Authorization": "Bearer s19-admin-secret-token"}
            )
    finally:
        await http_client.aclose()

    assert (
        _sample_value(
            scrape.text,
            "gw_circuit_probe_total",
            {"provider": "mock", "model": "mock-small", "result": "failure"},
        )
        == 1.0
    )
    assert (
        _sample_value(
            scrape.text,
            "gw_circuit_probe_total",
            {"provider": "mock", "model": "mock-small", "result": "success"},
        )
        == 1.0
    )


async def test_half_open_50_concurrent_requests_issue_exactly_one_probe(
    real_redis: Redis,
) -> None:
    primary_should_fail = True
    probe_calls = 0

    class _SlowPrimaryTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal probe_calls
            if request.url.host == "mock-llm":
                probe_calls += 1
                if primary_should_fail:
                    return httpx.Response(503, json={"error": {"message": "trip"}})
                await asyncio.sleep(0.15)
                return httpx.Response(200, json=_ok_json("primary-won-probe"))
            return httpx.Response(200, json=_ok_json("fallback-b"))

    app, http_client, _, _ = _build_redis_gateway(
        real_redis=real_redis,
        transport=_SlowPrimaryTransport(),
        failure_threshold=2,
        open_seconds=0.5,
        probe_timeout_seconds=5.0,
        max_retries=0,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            for _ in range(2):
                await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                )
            assert probe_calls == 2

            await asyncio.sleep(0.6)
            probe_calls = 0
            primary_should_fail = False

            responses = await asyncio.gather(
                *[
                    client.post(
                        "/v1/chat/completions",
                        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    for _ in range(50)
                ]
            )
    finally:
        await http_client.aclose()

    assert len(responses) == 50
    assert all(r.status_code == 200 for r in responses)
    assert probe_calls == 1
    providers = [r.headers["X-GW-Provider"] for r in responses]
    assert providers.count("mock") == 1
    assert providers.count("mock_b") == 49


async def test_expired_half_open_probe_lease_unwedges_circuit(real_redis: Redis) -> None:
    breaker = CircuitBreaker(
        enabled=True,
        failure_threshold=2,
        open_seconds=0.4,
        probe_timeout_seconds=0.4,
        redis_client=real_redis,
    )
    cand = CandidateConfig(provider="mock", model="mock-small")
    await breaker.record_attempt_result(cand, is_failure=True)
    await breaker.record_attempt_result(cand, is_failure=True)

    assert (await breaker.acquire_candidate(cand)).skip is True
    await asyncio.sleep(0.5)

    # Acquire probe lease and simulate worker crash (never calling record_attempt_result)
    leaked_probe = await breaker.acquire_candidate(cand)
    assert leaked_probe.skip is False
    assert leaked_probe.is_probe is True
    assert leaked_probe.state == "half_open"

    # While probe lease is valid, another caller is skipped
    blocked = await breaker.acquire_candidate(cand)
    assert blocked.skip is True

    # After probe_timeout_seconds elapses, circuit unwedges and grants a fresh probe lease
    await asyncio.sleep(0.5)
    recovered_probe = await breaker.acquire_candidate(cand)
    assert recovered_probe.skip is False
    assert recovered_probe.is_probe is True
    assert recovered_probe.probe_token != leaked_probe.probe_token

    await breaker.record_attempt_result(
        cand, is_failure=False, probe_token=recovered_probe.probe_token
    )
    assert (await breaker.get_status(cand)).state == "closed"


async def test_4xx_client_errors_and_disconnects_never_count_or_wedge_probe(
    real_redis: Redis,
) -> None:
    mode = "400"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mock-llm":
            if mode in {"400", "413", "422"}:
                return httpx.Response(int(mode), json={"error": {"message": "bad input"}})
            if mode == "503":
                return httpx.Response(503, json={"error": {"message": "down"}})
            return httpx.Response(200, json=_ok_json("primary-ok"))
        return httpx.Response(200, json=_ok_json("secondary-ok"))

    app, http_client, _, _ = _build_redis_gateway(
        real_redis=real_redis,
        handler=handler,
        failure_threshold=2,
        open_seconds=0.4,
        max_retries=0,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            for st in ("400", "413", "422"):
                mode = st
                r = await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r.status_code == 400

            c_status = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert c_status.json()["circuits"][0]["consecutive_failures"] == 0
            assert c_status.json()["circuits"][0]["error_rate"] == 0.0

            # Open circuit with two 503s, wait for half-open, send a 400 during probe ->
            # probe lease must release uncounted so the next ok request succeeds.
            mode = "503"
            for _ in range(2):
                await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                )
            await asyncio.sleep(0.5)
            mode = "400"
            r400 = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r400.status_code == 400

            mode = "200"
            r_ok = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_ok.status_code == 200
            assert r_ok.headers["X-GW-Provider"] == "mock"
            c_final = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert c_final.json()["circuits"][0]["state"] == "closed"
    finally:
        await http_client.aclose()


async def test_all_open_real_redis_tpm_refund_and_admin_reset(real_redis: Redis) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "both down"}})

    app, http_client, log_writer, _ = _build_redis_gateway(
        real_redis=real_redis,
        handler=handler,
        failure_threshold=2,
        open_seconds=5.0,
        max_retries=0,
        use_real_rate_limiter=True,
        tpm_limit=500,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            for _ in range(2):
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "fast",
                        "max_tokens": 50,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert r.status_code == 502

            # Both circuits now open -> 503 circuit_open with Retry-After & zero TPM net deduction
            r503 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "max_tokens": 50,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r503.status_code == 503
            assert int(r503.headers["Retry-After"]) >= 1
            assert r503.json()["error"]["code"] == "circuit_open"

            # Real Redis TPM bucket still holds full 500 tokens (reserved 51 then refunded 51)
            tpm_key = "gw:rl:00000000-0000-0000-0000-000000000920:tpm"
            stored_tokens = await real_redis.hget(tpm_key, "tokens")
            assert float(stored_tokens) == pytest.approx(500.0, abs=1.0)
            assert log_writer.entries[-1].status_code == 503
            assert log_writer.entries[-1].error_type == "circuit_open"
            assert log_writer.entries[-1].attempted_candidates == 0

            # Admin reset forces primary closed again
            reset_res = await client.post(
                "/admin/circuits/mock/mock-small/reset",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert reset_res.status_code == 200
            assert reset_res.json()["state"] == "closed"
    finally:
        await http_client.aclose()


async def test_hanging_dual_mock_integration_latencies_and_recovery(
    real_redis: Redis,
) -> None:
    """Two mock_llm apps: hang timeouts + fallback -> open fast skips -> probe recovery."""
    primary_calls = 0
    secondary_calls = 0
    mock_primary = create_mock_app(MockSettings(hang_seconds=2.5, output_tokens=6))
    mock_secondary = create_mock_app(MockSettings(hang_seconds=0.0, output_tokens=6))
    t_primary = httpx.ASGITransport(app=mock_primary)
    t_secondary = httpx.ASGITransport(app=mock_secondary)

    class _DualMockRouterTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal primary_calls, secondary_calls
            if request.url.host == "mock-llm":
                primary_calls += 1
                return await t_primary.handle_async_request(request)
            secondary_calls += 1
            return await t_secondary.handle_async_request(request)

    app, http_client, _, _ = _build_redis_gateway(
        real_redis=real_redis,
        transport=_DualMockRouterTransport(),
        failure_threshold=3,
        open_seconds=1.0,
        candidate_timeout_seconds=0.35,
        max_retries=0,
    )
    latencies_ms: list[float] = []
    providers: list[str] = []
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            # 1..3: primary hangs up to 0.35s candidate timeout and falls back to mock_b
            for i in range(3):
                t0 = time.perf_counter()
                r = await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": f"h{i}"}]},
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                providers.append(r.headers["X-GW-Provider"])
                assert r.status_code == 200
                assert r.headers["X-GW-Provider"] == "mock_b"
                assert latencies_ms[-1] >= 300.0

            assert primary_calls == 3

            # 4..6: primary circuit open -> requests complete in milliseconds via mock_b
            for i in range(3):
                t0 = time.perf_counter()
                r = await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": f"f{i}"}]},
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                providers.append(r.headers["X-GW-Provider"])
                assert r.status_code == 200
                assert r.headers["X-GW-Provider"] == "mock_b"
                assert latencies_ms[-1] < 100.0

            assert primary_calls == 3

            # Recover primary after open period elapses -> half-open probe closes circuit
            await asyncio.sleep(1.1)
            mock_primary.state.settings.hang_seconds = 0.0
            t0 = time.perf_counter()
            r_rec = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "probe"}]},
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            providers.append(r_rec.headers["X-GW-Provider"])
            assert r_rec.status_code == 200
            assert r_rec.headers["X-GW-Provider"] == "mock"
            assert latencies_ms[-1] < 100.0

            circuits = await client.get(
                "/admin/circuits",
                headers={"Authorization": "Bearer s19-admin-secret-token"},
            )
            assert circuits.json()["circuits"][0]["state"] == "closed"
    finally:
        await http_client.aclose()

    assert primary_calls == 4
    assert secondary_calls == 6
    assert providers == ["mock_b", "mock_b", "mock_b", "mock_b", "mock_b", "mock_b", "mock"]
    print(f"hanging_integration_latencies_ms={[round(x, 1) for x in latencies_ms]}")


async def test_open_skip_fallback_accounting_metrics_and_cache_skip(
    real_redis: Redis,
) -> None:
    """Skipped open primary sets fallback_used=True, records circuit_open, and skips caches."""
    class _SpySemanticCache(SemanticCache):
        def __init__(self) -> None:
            embedder = DeterministicFakeEmbedder(dim=384)
            embedder.load()
            super().__init__(
                embedder=embedder,
                threshold=0.92,
                ttl_seconds=60,
                max_entries=50,
                enabled=True,
            )
            self.lookup_calls = 0
            self.store_calls = 0

        async def lookup(self, *_args: Any, **_kwargs: Any) -> SemanticLookupResult:
            self.lookup_calls += 1
            return SemanticLookupResult()

        async def store(self, *_args: Any, **_kwargs: Any) -> bool:
            self.store_calls += 1
            return True

    sem_cache = _SpySemanticCache()
    exact_cache = ExactCache(ttl_seconds=60, max_entries=100)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mock-llm":
            return httpx.Response(503, json={"error": {"message": "primary down"}})
        return httpx.Response(200, json=_ok_json("from-mock-b"))

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    log_writer = _ListLogWriter()
    metrics = GatewayMetrics()
    cfg = Settings(
        _env_file=None,
        admin_token="s19-admin-secret-token",
        upstream_max_retries=0,
        upstream_retry_base_delay_seconds=0.0,
        upstream_retry_max_delay_seconds=0.01,
        upstream_candidate_timeout_seconds=1.0,
        upstream_total_timeout_seconds=10.0,
        cache_fallback_responses=False,
        semantic_cache_enabled=True,
        semantic_cache_default_enabled=True,
        circuit_enabled=True,
        circuit_failure_threshold=2,
        circuit_open_seconds=5.0,
        circuit_probe_timeout_seconds=2.0,
        circuit_window_size=5,
        circuit_min_samples=5,
    )
    app = create_app(
        settings=cfg,
        models_config=_dual_models(),
        http_client=http_client,
        redis_client=real_redis,
        log_writer=log_writer,  # type: ignore[arg-type]
        metrics=metrics,
        exact_cache=exact_cache,
        semantic_cache=sem_cache,
        retry_budget=ProviderRetryBudget(ratio=1.0, min_allowance=20),
    )
    app.state.rate_limiter = _SpyRateLimiter()
    sem_key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000921"),
        name="s19-cache-key",
        key_prefix="gw_live_s19c",
        rpm_limit=0,
        tpm_limit=1000,
        daily_budget_usd=None,
        cache_namespace="s19-cache-ns",
        is_active=True,
        semantic_cache_enabled=True,
    )
    app.dependency_overrides[require_api_key] = lambda: sem_key

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            # Trip primary circuit open with two uncached failures
            for i in range(2):
                r = await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": f"trip {i}"}]},
                )
                assert r.status_code == 200
                assert r.headers["X-GW-Provider"] == "mock_b"

            breaker: CircuitBreaker = app.state.circuit_breaker
            ttl = await real_redis.ttl(circuit_redis_key("mock", "mock-small"))
            min_required = (
                breaker.open_seconds
                + breaker.probe_timeout_seconds
                + breaker.window_refill_seconds
            )
            assert ttl > min_required

            # Cache-eligible request with primary skipped: answered by mock_b, fallback_used=True,
            # NOT written to exact or semantic cache!
            r_skip1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "temperature": 0,
                    "messages": [{"role": "user", "content": "cache-eligibility-check"}],
                },
            )
            assert r_skip1.status_code == 200
            assert r_skip1.headers["X-GW-Provider"] == "mock_b"
            assert r_skip1.headers["X-GW-Cache"] == "MISS"

            # Identical repeat must STILL miss exact cache; semantic cache store was never called
            r_skip2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "temperature": 0,
                    "messages": [{"role": "user", "content": "cache-eligibility-check"}],
                },
            )
            assert r_skip2.status_code == 200
            assert r_skip2.headers["X-GW-Provider"] == "mock_b"
            assert r_skip2.headers["X-GW-Cache"] == "MISS"

            scrape = await client.get(
                "/metrics", headers={"Authorization": "Bearer s19-admin-secret-token"}
            )
            exact_keys = await real_redis.keys("gw:cache:exact:*")
    finally:
        await http_client.aclose()

    assert exact_keys == []
    assert sem_cache.lookup_calls >= 2
    assert sem_cache.store_calls == 0
    assert log_writer.entries[-2].fallback_used is True
    assert log_writer.entries[-2].resolved_provider == "mock_b"
    assert log_writer.entries[-2].attempted_candidates == 1
    assert log_writer.entries[-1].fallback_used is True
    assert (
        _sample_value(
            scrape.text,
            "gw_fallbacks_total",
            {"from_provider": "mock", "to_provider": "mock_b", "reason": "circuit_open"},
        )
        == 2.0
    )


async def test_disconnect_during_half_open_probe_releases_lease_uncounted(
    real_redis: Redis,
) -> None:
    """Client disconnect mid-half-open probe releases the lease uncounted so next probe runs."""
    from starlette.requests import Request as StarletteRequest

    from app.pipeline.fallback import execute_with_fallback
    from app.pipeline.retry import ClientDisconnectedError, ProviderRetryBudget, RetryConfig

    breaker = CircuitBreaker(
        enabled=True,
        failure_threshold=2,
        open_seconds=0.4,
        probe_timeout_seconds=10.0,
        redis_client=real_redis,
        metrics=GatewayMetrics(),
    )
    cand = CandidateConfig(provider="mock", model="mock-small")
    await breaker.record_attempt_result(cand, is_failure=True)
    await breaker.record_attempt_result(cand, is_failure=True)
    await asyncio.sleep(0.5)

    disconnected_flag = False
    probe_started = asyncio.Event()

    async def _receive() -> dict[str, Any]:
        if disconnected_flag:
            return {"type": "http.disconnect"}
        await asyncio.sleep(0.01)
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
        "query_string": b"",
    }
    req = StarletteRequest(scope, _receive)
    settings = Settings(_env_file=None, admin_token="s19-admin-secret-token")
    retry_cfg = RetryConfig(
        connect_timeout_seconds=2.0,
        ttft_timeout_seconds=5.0,
        stream_idle_timeout_seconds=5.0,
        total_timeout_seconds=10.0,
        max_retries=0,
        base_delay_seconds=0.0,
        max_delay_seconds=0.01,
        retry_after_max_seconds=1.0,
    )

    class _DummyTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            del request
            return httpx.Response(200, json=_ok_json("ok"))

    http_client = httpx.AsyncClient(transport=_DummyTransport())

    async def _hanging_probe_attempt(*_args: Any) -> dict[str, Any]:
        probe_started.set()
        await asyncio.sleep(5.0)
        return _ok_json("unreachable")

    try:
        task = asyncio.create_task(
            execute_with_fallback(
                request=req,
                candidates=[cand],
                fallback_disabled=False,
                settings=settings,
                retry_cfg=retry_cfg,
                budget=ProviderRetryBudget(ratio=1.0, min_allowance=5),
                provider_builder=lambda c: build_provider(c.provider, settings, http_client),
                attempt_fn=_hanging_probe_attempt,
                circuit_breaker=breaker,
            )
        )
        await probe_started.wait()
        disconnected_flag = True
        with pytest.raises(ClientDisconnectedError):
            await task

        # Lease released without recording failure or closing/reopening: state remains half_open
        # with cleared probe_token so the very next caller immediately acquires a fresh probe!
        status_after_disc = await breaker.get_status(cand)
        assert status_after_disc.state == "half_open"
        raw_token = await real_redis.hget(circuit_redis_key("mock", "mock-small"), "probe_token")
        assert raw_token == ""

        # Next healthy caller immediately acquires probe (does not skip) and closes circuit
        disconnected_flag = False
        req2 = StarletteRequest(scope, _receive)
        outcome = await execute_with_fallback(
            request=req2,
            candidates=[cand],
            fallback_disabled=False,
            settings=settings,
            retry_cfg=retry_cfg,
            budget=ProviderRetryBudget(ratio=1.0, min_allowance=5),
            provider_builder=lambda c: build_provider(c.provider, settings, http_client),
            attempt_fn=lambda *_a: asyncio.sleep(0.0, result=_ok_json("recovered")),
            circuit_breaker=breaker,
        )
        assert outcome.value["choices"][0]["message"]["content"] == "recovered"
        assert (await breaker.get_status(cand)).state == "closed"
    finally:
        await http_client.aclose()
