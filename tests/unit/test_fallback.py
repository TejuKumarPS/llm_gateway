"""Unit tests for S18 fallback chains, error matrix, deadlines, streaming, caching, and metrics."""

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
    ModelPricing,
    ModelsConfig,
    PricingConfig,
    ProviderConfig,
    Settings,
)
from app.main import create_app
from app.metrics import GatewayMetrics
from app.pipeline.cache import ExactCache
from app.pipeline.fallback import should_skip_candidate
from app.pipeline.ratelimit import RPMRateLimiter
from app.pipeline.retry import ProviderRetryBudget
from tests.unit.test_cache import _InMemoryExactCacheRedis as ExactFakeRedis
from tests.unit.test_retry import FakeClock, _ListLogWriter, _SpyRateLimiter


def _ok_completion(
    *,
    content: str = "final answer",
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-s18",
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


def _test_key() -> AuthenticatedKey:
    return AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000818"),
        name="s18-fallback-key",
        key_prefix="gw_live_s18",
        rpm_limit=0,
        tpm_limit=1000,
        daily_budget_usd=None,
        cache_namespace="s18-ns",
        is_active=True,
    )


def _dual_models(*, secondary_model: str = "mock-large") -> ModelsConfig:
    return ModelsConfig(
        providers={
            "mock": ProviderConfig(supports_stream_usage=True),
            "mock_b": ProviderConfig(supports_stream_usage=True),
        },
        aliases={
            "fast": AliasConfig(
                candidates=[
                    CandidateConfig(provider="mock", model="mock-small"),
                    CandidateConfig(provider="mock_b", model=secondary_model),
                ]
            )
        },
    )


def _make_fallback_app(
    *,
    handler: Any,
    settings: Settings | None = None,
    models_config: ModelsConfig | None = None,
    pricing_config: PricingConfig | None = None,
    clock: FakeClock | None = None,
    rate_limiter: RPMRateLimiter | None = None,
    redis_client: Any = None,
    retry_budget: ProviderRetryBudget | None = None,
    should_skip_fn: Any = None,
) -> tuple[FastAPI, httpx.AsyncClient, _ListLogWriter, GatewayMetrics, FakeClock]:
    fake_clock = clock or FakeClock()

    async def instant_sleep(delay: float) -> None:
        fake_clock.advance(delay)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    log_writer = _ListLogWriter()
    metrics = GatewayMetrics()
    cfg = settings or Settings(
        _env_file=None,
        admin_token="s18-admin-secret-token",
        upstream_max_retries=2,
        upstream_retry_base_delay_seconds=0.1,
        upstream_retry_max_delay_seconds=1.0,
        upstream_candidate_timeout_seconds=25.0,
        upstream_total_timeout_seconds=60.0,
        max_total_attempts=4,
    )
    app = create_app(
        settings=cfg,
        models_config=models_config or _dual_models(),
        pricing_config=pricing_config,
        http_client=http_client,
        redis_client=redis_client,
        log_writer=log_writer,
        metrics=metrics,
        retry_budget=retry_budget,
        retry_clock=fake_clock,
        retry_sleep=instant_sleep,
        retry_rng=lambda: 0.5,
        should_skip_candidate=should_skip_fn,
    )
    if rate_limiter is not None:
        app.state.rate_limiter = rate_limiter
    key = _test_key()
    app.dependency_overrides[require_api_key] = lambda: key
    return app, http_client, log_writer, metrics, fake_clock


async def test_primary_exhausts_retries_then_fallback_succeeds_exact_accounting() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        host = request.url.host
        calls.append((host, body["model"]))
        if host == "mock-llm":
            return httpx.Response(503, json={"error": {"message": "primary overloaded"}})
        return httpx.Response(
            200,
            json=_ok_completion(content="from-secondary", prompt_tokens=10, completion_tokens=20),
        )

    pricing = PricingConfig(
        models={
            "mock-small": ModelPricing(
                input_per_million_usd=Decimal("0.15"),
                output_per_million_usd=Decimal("0.60"),
                billing_label="virtual",
                source_url="https://openai.com/api/pricing/",
                effective_date="2026-11-26",
            ),
            "mock-large": ModelPricing(
                input_per_million_usd=Decimal("2.50"),
                output_per_million_usd=Decimal("10.00"),
                billing_label="virtual",
                source_url="https://openai.com/api/pricing/",
                effective_date="2026-11-26",
            ),
        }
    )
    spy_rl = _SpyRateLimiter(tpm_limit=1000)
    clock = FakeClock()
    budget = ProviderRetryBudget(
        ratio=1.0, window_seconds=60.0, min_allowance=5, clock=clock
    )
    app, http_client, log_writer, _metrics, _ = _make_fallback_app(
        handler=handler,
        pricing_config=pricing,
        clock=clock,
        rate_limiter=spy_rl,
        retry_budget=budget,
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 50,
                },
            )
            m_text = (
                await client.get(
                    "/metrics", headers={"Authorization": "Bearer s18-admin-secret-token"}
                )
            ).text
    finally:
        await http_client.aclose()

    assert resp.status_code == 200
    assert resp.headers["X-GW-Provider"] == "mock_b"
    assert resp.headers["X-GW-Model"] == "mock-large"
    assert resp.headers["X-GW-Cache"] == "BYPASS"
    assert resp.json()["choices"][0]["message"]["content"] == "from-secondary"

    # 3 attempts on mock (1 + 2 retries) then 1 attempt on mock_b
    assert calls == [
        ("mock-llm", "mock-small"),
        ("mock-llm", "mock-small"),
        ("mock-llm", "mock-small"),
        ("mock-llm-b", "mock-large"),
    ]
    # Moving to fallback did NOT add a retry to mock's or mock_b's retry budget
    assert budget.stats("mock") == (1, 2)
    assert budget.stats("mock_b") == (1, 0)

    # Cost computed using winning candidate's model (mock-large), not mock-small
    expected_cost = pricing.compute_cost_usd("mock-large", 10, 20)
    assert len(log_writer.entries) == 1
    row = log_writer.entries[0]
    assert row.resolved_provider == "mock_b"
    assert row.resolved_model == "mock-large"
    assert row.fallback_used is True
    assert row.attempted_candidates == 2
    assert row.retries == 2
    assert row.cost_usd == expected_cost
    assert row.prompt_tokens == 10
    assert row.completion_tokens == 20

    # TPM reserved once and refunded once
    assert spy_rl.admissions == 1
    assert len(spy_rl.refunds) == 1
    assert spy_rl.refunds[0][1] == 30

    # Metrics counted once per client request + exact fallback/retry/attempt counts
    assert (
        _sample_value(
            m_text,
            "gw_requests_total",
            {"status": "200", "cache": "BYPASS", "provider": "mock_b", "model": "fast"},
        )
        == 1.0
    )
    assert (
        _sample_value(
            m_text,
            "gw_fallbacks_total",
            {"from_provider": "mock", "to_provider": "mock_b", "reason": "5xx"},
        )
        == 1.0
    )
    assert _sample_value(m_text, "gw_retries_total", {"provider": "mock", "reason": "5xx"}) == 2.0
    assert _sample_value(m_text, "gw_attempts_per_request_count") == 1.0
    assert _sample_value(m_text, "gw_attempts_per_request_sum") == 4.0


async def test_both_candidates_fail_returns_502_and_never_503_or_secret_leak() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mock-llm":
            return httpx.Response(500, json={"error": {"message": "primary down"}})
        return httpx.Response(
            401, json={"error": {"message": "invalid sk-live-secret-999"}}
        )

    spy_rl = _SpyRateLimiter()
    app, http_client, log_writer, _, _ = _make_fallback_app(
        handler=handler, rate_limiter=spy_rl
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            m_text = (
                await client.get(
                    "/metrics", headers={"Authorization": "Bearer s18-admin-secret-token"}
                )
            ).text
    finally:
        await http_client.aclose()

    assert resp.status_code == 502
    err = resp.json()["error"]
    assert err["type"] == "upstream_error"
    assert "sk-live-secret-999" not in err["message"]
    assert "mock" not in err["message"].lower()

    assert spy_rl.admissions == 1
    assert len(spy_rl.refunds) == 1
    assert spy_rl.refunds[0][1] == 0
    assert len(log_writer.entries) == 1
    assert log_writer.entries[0].status_code == 502
    assert log_writer.entries[0].fallback_used is True
    assert log_writer.entries[0].attempted_candidates == 2
    assert (
        _sample_value(
            m_text,
            "gw_requests_total",
            {"status": "502", "cache": "BYPASS", "provider": "mock_b", "model": "fast"},
        )
        == 1.0
    )


@pytest.mark.parametrize("bad_status", [400, 413, 422])
async def test_400_413_422_do_not_fall_back(bad_status: int) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(bad_status, json={"error": {"message": "bad client payload"}})

    app, http_client, log_writer, _, _ = _make_fallback_app(handler=handler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            m_text = (
                await client.get(
                    "/metrics", headers={"Authorization": "Bearer s18-admin-secret-token"}
                )
            ).text
    finally:
        await http_client.aclose()

    assert resp.status_code == 400
    assert calls == ["mock-llm"]  # Never retried and never fell back to mock-llm-b
    assert log_writer.entries[0].fallback_used is False
    assert log_writer.entries[0].attempted_candidates == 1
    assert (
        _sample_value(
            m_text,
            "gw_fallbacks_total",
            {"from_provider": "mock", "to_provider": "mock_b", "reason": "unknown"},
        )
        == 0.0
    )


@pytest.mark.parametrize("misconfig_status", [401, 403, 404])
async def test_401_403_404_fall_back_immediately_without_retrying_primary(
    misconfig_status: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "mock-llm":
            return httpx.Response(misconfig_status, json={"error": {"message": "misconfigured"}})
        return httpx.Response(200, json=_ok_completion(content="ok-after-misconfig"))

    app, http_client, log_writer, _, _ = _make_fallback_app(handler=handler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            _ = capsys.readouterr()
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            m_text = (
                await client.get(
                    "/metrics", headers={"Authorization": "Bearer s18-admin-secret-token"}
                )
            ).text
    finally:
        await http_client.aclose()

    assert resp.status_code == 200
    assert resp.headers["X-GW-Provider"] == "mock_b"
    assert calls == ["mock-llm", "mock-llm-b"]  # 1 try on primary (no retry), then fallback
    assert log_writer.entries[0].retries == 0
    assert log_writer.entries[0].fallback_used is True
    assert log_writer.entries[0].attempted_candidates == 2
    assert (
        _sample_value(
            m_text,
            "gw_fallbacks_total",
            {
                "from_provider": "mock",
                "to_provider": "mock_b",
                "reason": str(misconfig_status),
            },
        )
        == 1.0
    )
    out = capsys.readouterr().out
    assert "upstream_fallback_triggered" in out
    assert f'"reason": "{misconfig_status}"' in out
    assert '"level": "warning"' in out


async def test_x_gw_fallback_off_and_should_skip_candidate_hook() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "mock-llm":
            return httpx.Response(503, json={"error": {"message": "primary down"}})
        return httpx.Response(200, json=_ok_completion(content="secondary-ok"))

    # Default S18 hook always returns False
    assert should_skip_candidate(CandidateConfig(provider="mock", model="mock-small")) is False

    app, http_client, log_writer, _, _ = _make_fallback_app(handler=handler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp_off = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Fallback": "off"},
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        await http_client.aclose()

    assert resp_off.status_code == 502
    assert calls == ["mock-llm", "mock-llm", "mock-llm"]  # Primary retried, never fell back
    assert log_writer.entries[0].fallback_used is False
    assert log_writer.entries[0].attempted_candidates == 1

    # Verify plugging in a custom should_skip_candidate hook skips candidate 0 cleanly
    calls.clear()
    app2, http_client2, log_writer2, _, _ = _make_fallback_app(
        handler=handler,
        should_skip_fn=lambda cand: cand.provider == "mock",
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://gw.test"
        ) as client2:
            resp_skip = await client2.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        await http_client2.aclose()

    assert resp_skip.status_code == 200
    assert resp_skip.headers["X-GW-Provider"] == "mock_b"
    assert calls == ["mock-llm-b"]
    assert log_writer2.entries[0].fallback_used is True


async def test_max_total_attempts_and_candidate_timeout_enforced() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(502, json={"error": {"message": "all failing"}})

    # 3-candidate chain with max_total_attempts=4, upstream_max_retries=2:
    # Reserve >=1 attempt per remaining candidate: cand 1 <= 2, cand 2 = 1, cand 3 = 1
    three_cands = ModelsConfig(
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
    app, http_client, _, _, _ = _make_fallback_app(
        handler=handler,
        models_config=three_cands,
        settings=Settings(
            _env_file=None,
            admin_token="s18-admin-secret-token",
            provider_openai_api_key="sk-test-key",
            upstream_max_retries=2,
            max_total_attempts=4,
            upstream_retry_base_delay_seconds=0.0,
        ),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            m_text = (
                await client.get(
                    "/metrics", headers={"Authorization": "Bearer s18-admin-secret-token"}
                )
            ).text
    finally:
        await http_client.aclose()

    assert resp.status_code == 502
    assert calls == ["mock-llm", "mock-llm", "mock-llm-b", "api.openai.com"]
    assert _sample_value(m_text, "gw_attempts_per_request_sum") == 4.0

    # Also verify candidate 3 still gets reached and succeeds on attempt 4 when cand 1 & 2 fail
    calls_third: list[str] = []

    def third_wins_handler(request: httpx.Request) -> httpx.Response:
        calls_third.append(request.url.host)
        if request.url.host == "api.openai.com":
            return httpx.Response(200, json=_ok_completion(content="third-candidate-ok"))
        return httpx.Response(503, json={"error": {"message": "upstream 503"}})

    app_3rd, hc_3rd, lw_3rd, _, _ = _make_fallback_app(
        handler=third_wins_handler,
        models_config=three_cands,
        settings=Settings(
            _env_file=None,
            admin_token="s18-admin-secret-token",
            provider_openai_api_key="sk-test-key",
            upstream_max_retries=2,
            max_total_attempts=4,
            upstream_retry_base_delay_seconds=0.0,
        ),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_3rd), base_url="http://gw.test"
        ) as client_3rd:
            r_3rd = await client_3rd.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        await hc_3rd.aclose()

    assert r_3rd.status_code == 200
    assert r_3rd.headers["X-GW-Provider"] == "openai"
    assert calls_third == ["mock-llm", "mock-llm", "mock-llm-b", "api.openai.com"]
    assert lw_3rd.entries[0].attempted_candidates == 3
    assert lw_3rd.entries[0].fallback_used is True

    # Candidate timeout (25s) bounds slow candidate while total deadline (60s) allows fallback
    clock = FakeClock()

    def slow_primary_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mock-llm":
            # Primary consumes its 25s candidate timeout (with short test wait_for/timeout)
            clock.advance(25.0)
            raise httpx.ReadTimeout("slow candidate timeout")
        return httpx.Response(200, json=_ok_completion(content="fast-fallback"))

    app2, http_client2, _, _, _ = _make_fallback_app(
        handler=slow_primary_handler,
        clock=clock,
        settings=Settings(
            _env_file=None,
            admin_token="s18-admin-secret-token",
            upstream_max_retries=2,
            upstream_candidate_timeout_seconds=25.0,
            upstream_total_timeout_seconds=60.0,
        ),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://gw.test"
        ) as client2:
            resp2 = await client2.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            m_text2 = (
                await client2.get(
                    "/metrics", headers={"Authorization": "Bearer s18-admin-secret-token"}
                )
            ).text
    finally:
        await http_client2.aclose()

    assert resp2.status_code == 200
    assert resp2.headers["X-GW-Provider"] == "mock_b"
    assert (
        _sample_value(
            m_text2,
            "gw_fallbacks_total",
            {"from_provider": "mock", "to_provider": "mock_b", "reason": "timeout"},
        )
        == 1.0
    )

    # If total deadline expires mid-chain -> stops immediately and returns 504 gateway_timeout
    clock3 = FakeClock()

    def total_exhaust_handler(request: httpx.Request) -> httpx.Response:
        clock3.advance(60.0)
        raise httpx.ReadTimeout("exceeded shared total deadline")

    app3, http_client3, _, _, _ = _make_fallback_app(
        handler=total_exhaust_handler,
        clock=clock3,
        settings=Settings(
            _env_file=None,
            admin_token="s18-admin-secret-token",
            upstream_max_retries=2,
            upstream_candidate_timeout_seconds=25.0,
            upstream_total_timeout_seconds=60.0,
        ),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app3), base_url="http://gw.test"
        ) as client3:
            resp3 = await client3.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        await http_client3.aclose()

    assert resp3.status_code == 504
    assert resp3.json()["error"]["code"] == "gateway_timeout"


async def test_streaming_fallback_before_first_byte_and_no_switch_after_first_chunk() -> None:
    stream_calls: list[str] = []

    class _GoodStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"sb1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-large","choices":[{"index":0,"delta":{"role":"assistant",'
                b'"content":"hi from b"},"finish_reason":"stop"}]}\n\n'
            )
            yield (
                b'data: {"id":"sb1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-large","choices":[],"usage":{"prompt_tokens":4,"completion_tokens":3,"total_tokens":7}}\n\n'
                b"data: [DONE]\n\n"
            )

    def pre_stream_handler(request: httpx.Request) -> httpx.Response:
        stream_calls.append(request.url.host)
        if request.url.host == "mock-llm":
            return httpx.Response(503, json={"error": {"message": "pre-stream failure"}})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_GoodStream(),
        )

    app1, hc1, lw1, _, _ = _make_fallback_app(
        handler=pre_stream_handler,
        settings=Settings(
            _env_file=None,
            admin_token="s18-admin-secret-token",
            upstream_max_retries=0,
        ),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://gw.test"
        ) as client1:
            r1 = await client1.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Provider"] == "mock_b"
            assert "hi from b" in r1.text
    finally:
        await hc1.aclose()

    assert stream_calls == ["mock-llm", "mock-llm-b"]
    assert lw1.entries[0].fallback_used is True
    assert lw1.entries[0].attempted_candidates == 2

    # Mid-stream failure AFTER first chunk: MUST NOT switch to mock-llm-b
    mid_calls: list[str] = []

    class _FailMidStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"sa1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},'
                b'"finish_reason":null}]}\n\n'
            )
            raise httpx.ReadTimeout("mid-stream stalled")

    def mid_stream_handler(request: httpx.Request) -> httpx.Response:
        mid_calls.append(request.url.host)
        if request.url.host == "mock-llm":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FailMidStream(),
            )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_GoodStream()
        )

    app2, hc2, lw2, _, _ = _make_fallback_app(handler=mid_stream_handler)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://gw.test"
        ) as client2:
            r2 = await client2.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert r2.status_code == 200
            assert "partial" in r2.text
            assert '"error"' in r2.text
            assert "data: [DONE]" in r2.text
    finally:
        await hc2.aclose()

    assert mid_calls == ["mock-llm"]  # Never switched to mock-llm-b after first chunk
    assert lw2.entries[0].fallback_used is False
    assert lw2.entries[0].attempted_candidates == 1


async def test_fallback_cache_safety_does_not_cache_fallback_by_default() -> None:
    from app.pipeline.semantic_cache import DeterministicFakeEmbedder, SemanticCache
    from tests.unit.test_semantic_cache import _InMemoryVectorSearchRedis

    fail_primary = True
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "mock-llm":
            if fail_primary:
                return httpx.Response(503, json={"error": {"message": "primary down"}})
            return httpx.Response(200, json=_ok_completion(content="healthy-primary"))
        return httpx.Response(200, json=_ok_completion(content="degraded-fallback"))

    redis_double = _InMemoryVectorSearchRedis()
    embedder = DeterministicFakeEmbedder(
        loaded=True,
        vector_map={
            "cache safety test": [1.0, 0.0] + [0.0] * 382,
            "cache safety paraphrase": [0.99, 0.14] + [0.0] * 382,
        },
    )
    sem_cache = SemanticCache(embedder=embedder, threshold=0.92, enabled=True)
    app, hc, _, _, _ = _make_fallback_app(
        handler=handler,
        redis_client=redis_double,
        settings=Settings(
            _env_file=None,
            admin_token="s18-admin-secret-token",
            upstream_max_retries=0,
            cache_fallback_responses=False,
            semantic_cache_enabled=True,
            semantic_cache_default_enabled=True,
        ),
    )
    app.state.exact_cache = ExactCache()
    app.state.semantic_cache = sem_cache
    payload = {
        "model": "fast",
        "messages": [{"role": "user", "content": "cache safety test"}],
        "temperature": 0.0,
        "max_tokens": 50,
    }
    paraphrase_payload = {
        "model": "fast",
        "messages": [{"role": "user", "content": "cache safety paraphrase"}],
        "temperature": 0.0,
        "max_tokens": 50,
    }

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            # 1. Primary fails, secondary serves -> neither exact nor semantic cache may store
            r1 = await client.post("/v1/chat/completions", json=payload)
            assert r1.status_code == 200
            assert r1.headers["X-GW-Provider"] == "mock_b"
            assert r1.headers["X-GW-Cache"] == "MISS"
            assert len(redis_double.kv) == 0
            assert len(redis_double.hashes) == 0

            # 2. Primary recovers -> must hit healthy primary, not stale fallback cache
            fail_primary = False
            r2 = await client.post("/v1/chat/completions", json=payload)
            assert r2.status_code == 200
            assert r2.headers["X-GW-Provider"] == "mock"
            assert r2.headers["X-GW-Cache"] == "MISS"
            assert r2.json()["choices"][0]["message"]["content"] == "healthy-primary"
            assert len(redis_double.kv) == 1
            assert len(redis_double.hashes) == 1

            # 3. Primary response was cached -> repeat hits exact & paraphrase hits semantic cache
            r3 = await client.post("/v1/chat/completions", json=payload)
            assert r3.status_code == 200
            assert r3.headers["X-GW-Provider"] == "cache"
            assert r3.headers["X-GW-Cache"] == "HIT-EXACT"

            r4 = await client.post("/v1/chat/completions", json=paraphrase_payload)
            assert r4.status_code == 200
            assert r4.headers["X-GW-Provider"] == "cache"
            assert r4.headers["X-GW-Cache"] == "HIT-SEMANTIC"
    finally:
        await hc.aclose()

    assert calls == ["mock-llm", "mock-llm-b", "mock-llm"]

    # When CACHE_FALLBACK_RESPONSES=true, fallback response IS cached
    fail_primary = True
    calls.clear()
    redis_double2 = ExactFakeRedis()
    app_allow, hc_allow, _, _, _ = _make_fallback_app(
        handler=handler,
        redis_client=redis_double2,
        settings=Settings(
            _env_file=None,
            admin_token="s18-admin-secret-token",
            upstream_max_retries=0,
            cache_fallback_responses=True,
        ),
    )
    app_allow.state.exact_cache = ExactCache()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_allow), base_url="http://gw.test"
        ) as client_allow:
            ra1 = await client_allow.post("/v1/chat/completions", json=payload)
            ra2 = await client_allow.post("/v1/chat/completions", json=payload)
            assert ra1.headers["X-GW-Provider"] == "mock_b"
            assert ra2.headers["X-GW-Provider"] == "cache"
            assert ra2.headers["X-GW-Cache"] == "HIT-EXACT"
    finally:
        await hc_allow.aclose()
    assert calls == ["mock-llm", "mock-llm-b"]
