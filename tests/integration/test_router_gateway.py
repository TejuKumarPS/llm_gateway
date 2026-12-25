"""Integration tests through the gateway for S21 routing, overrides, headers, and caching."""

import json
import uuid
from typing import Any

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import (
    Settings,
    load_models_config,
    load_pricing_config,
    load_routing_config,
)
from app.main import create_app
from app.metrics import GatewayMetrics
from app.pipeline.cache import ExactCache
from app.pipeline.semantic_cache import DeterministicFakeEmbedder, SemanticCache
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app
from tests.unit.test_retry import _ListLogWriter, _SpyRateLimiter

pytestmark = pytest.mark.asyncio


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


def _build_routing_gateway(
    real_redis: Redis,
    *,
    observed_upstream_models: list[str],
    sem_cache: SemanticCache | None = None,
) -> tuple[Any, httpx.AsyncClient, _ListLogWriter]:
    mock_small_app = create_mock_app(MockSettings(output_tokens=6))
    mock_large_app = create_mock_app(MockSettings(output_tokens=8))
    mock_b_app = create_mock_app(MockSettings(output_tokens=6))
    t_small = httpx.ASGITransport(app=mock_small_app)
    t_large = httpx.ASGITransport(app=mock_large_app)
    t_b = httpx.ASGITransport(app=mock_b_app)

    class _DualMockModelTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            req_model = str(payload.get("model", ""))
            observed_upstream_models.append(req_model)
            if request.url.host == "mock-llm-b":
                return await t_b.handle_async_request(request)
            if req_model == "mock-large":
                return await t_large.handle_async_request(request)
            return await t_small.handle_async_request(request)

    http_client = httpx.AsyncClient(transport=_DualMockModelTransport())
    log_writer = _ListLogWriter()
    metrics = GatewayMetrics()
    cfg = Settings(
        _env_file=None,
        admin_token="s21-admin-secret-token",
        semantic_cache_enabled=sem_cache is not None,
        semantic_cache_default_enabled=sem_cache is not None,
    )
    app = create_app(
        settings=cfg,
        models_config=load_models_config("config/models.yaml"),
        pricing_config=load_pricing_config("config/pricing.yaml"),
        routing_config=load_routing_config("config/routing.yaml"),
        http_client=http_client,
        redis_client=real_redis,
        log_writer=log_writer,  # type: ignore[arg-type]
        metrics=metrics,
        exact_cache=ExactCache(ttl_seconds=60, max_entries=100),
        semantic_cache=sem_cache,
    )
    app.state.rate_limiter = _SpyRateLimiter()
    key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000921"),
        name="s21-router-key",
        key_prefix="gw_live_s21",
        rpm_limit=0,
        tpm_limit=10000,
        daily_budget_usd=None,
        cache_namespace="s21-ns",
        is_active=True,
        semantic_cache_enabled=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key
    return app, http_client, log_writer


async def test_gateway_auto_routing_rules_headers_logs_and_metrics(
    real_redis: Redis,
) -> None:
    observed_models: list[str] = []
    app, http_client, log_writer = _build_routing_gateway(
        real_redis, observed_upstream_models=observed_models
    )
    long_prompt = "word " * 520

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            # 1. Default -> cheap (mock-small)
            r_def = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Cache": "bypass"},
                json={"model": "auto", "messages": [{"role": "user", "content": "Hello there"}]},
            )
            # 2. Code -> strong (mock-large)
            r_code = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Cache": "bypass"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "def add(x, y): return x + y"}],
                },
            )
            # 3. Reasoning -> strong (mock-large)
            r_reason = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Cache": "bypass"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Compare HTTP/2 and HTTP/3"}],
                },
            )
            # 4. Turns > 6 -> strong (mock-large)
            r_turns = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Cache": "bypass"},
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
                        for i in range(7)
                    ],
                },
            )
            # 5. Tokens > 500 -> strong (mock-large)
            r_tokens = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Cache": "bypass"},
                json={"model": "auto", "messages": [{"role": "user", "content": long_prompt}]},
            )
            # 6. Override short prompt to strong -> mock-large
            r_ov_strong = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Cache": "bypass", "X-GW-Route": "strong"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            # 7. Override code prompt to fast -> mock-small
            r_ov_fast = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Cache": "bypass", "X-GW-Route": "fast"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "SELECT * FROM t"}],
                },
            )
            # 8. Invalid X-GW-Route -> 400
            r_bad_route = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Route": "mock-large"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            # 9. Streaming auto code -> X-GW-Model=mock-large and X-GW-Route-Reason=code
            r_stream = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Cache": "bypass"},
                json={
                    "model": "auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": "function foo() { return 1; }"}],
                },
            )

            scrape = await client.get(
                "/metrics", headers={"Authorization": "Bearer s21-admin-secret-token"}
            )
    finally:
        await http_client.aclose()

    expected = [
        (r_def, "mock-small", "default"),
        (r_code, "mock-large", "code"),
        (r_reason, "mock-large", "reasoning"),
        (r_turns, "mock-large", "turns"),
        (r_tokens, "mock-large", "tokens"),
        (r_ov_strong, "mock-large", "override"),
        (r_ov_fast, "mock-small", "override"),
        (r_stream, "mock-large", "code"),
    ]
    for resp, exp_model, exp_reason in expected:
        assert resp.status_code == 200
        assert resp.headers["X-GW-Model"] == exp_model
        assert resp.headers["X-GW-Route-Reason"] == exp_reason

    assert r_bad_route.status_code == 400
    assert observed_models == [
        "mock-small",
        "mock-large",
        "mock-large",
        "mock-large",
        "mock-large",
        "mock-large",
        "mock-small",
        "mock-large",
    ]
    logged_reasons = [e.route_reason for e in log_writer.entries]
    assert logged_reasons == [
        "default",
        "code",
        "reasoning",
        "turns",
        "tokens",
        "override",
        "override",
        None,
        "code",
    ]
    assert log_writer.entries[0].requested_model == "auto"
    assert log_writer.entries[0].resolved_model == "mock-small"
    assert log_writer.entries[1].resolved_model == "mock-large"

    assert (
        _sample_value(scrape.text, "gw_routed_total", {"tier": "cheap", "reason": "default"})
        == 1.0
    )
    assert (
        _sample_value(scrape.text, "gw_routed_total", {"tier": "strong", "reason": "code"})
        == 2.0
    )
    assert (
        _sample_value(scrape.text, "gw_routed_total", {"tier": "strong", "reason": "reasoning"})
        == 1.0
    )
    assert (
        _sample_value(scrape.text, "gw_routed_total", {"tier": "strong", "reason": "turns"})
        == 1.0
    )
    assert (
        _sample_value(scrape.text, "gw_routed_total", {"tier": "strong", "reason": "tokens"}) == 1.0
    )
    assert (
        _sample_value(scrape.text, "gw_routed_total", {"tier": "strong", "reason": "override"})
        == 1.0
    )
    assert (
        _sample_value(scrape.text, "gw_routed_total", {"tier": "cheap", "reason": "override"})
        == 1.0
    )


async def test_cache_key_uses_routed_alias_so_cheap_and_strong_never_collide(
    real_redis: Redis,
) -> None:
    """`auto` requests routed to `fast` vs `strong` stay isolated in exact and semantic caches."""
    stored_sem_aliases: list[str] = []
    lookup_sem_aliases: list[str] = []

    class _RecordingSemanticCache(SemanticCache):
        async def lookup(
            self,
            redis_client: Any,
            *,
            namespace: str | None,
            model_alias: str,
            context_hash: str,
            params_hash: str,
            last_user_text: str,
        ) -> Any:
            del redis_client, namespace, context_hash, params_hash, last_user_text
            lookup_sem_aliases.append(model_alias)
            from app.pipeline.semantic_cache import SemanticLookupResult

            return SemanticLookupResult()

        async def store(
            self,
            redis_client: Any,
            *,
            namespace: str | None,
            model_alias: str,
            context_hash: str,
            params_hash: str,
            last_user_text: str,
            response: dict[str, Any],
            query_vector: bytes | None = None,
        ) -> bool:
            del (
                redis_client,
                namespace,
                context_hash,
                params_hash,
                last_user_text,
                response,
                query_vector,
            )
            stored_sem_aliases.append(model_alias)
            return True

    embedder = DeterministicFakeEmbedder(dim=384)
    embedder.load()
    sem_cache = _RecordingSemanticCache(
        embedder=embedder, threshold=0.92, ttl_seconds=60, max_entries=50, enabled=True
    )

    observed_models: list[str] = []
    app, http_client, _ = _build_routing_gateway(
        real_redis, observed_upstream_models=observed_models, sem_cache=sem_cache
    )
    req_body = {
        "model": "auto",
        "temperature": 0,
        "messages": [{"role": "user", "content": "Brief greeting please"}],
    }

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as client:
            # 1. Force identical prompt to strong -> MISS, stored under alias "strong" (mock-large)
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Route": "strong"},
                json=req_body,
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"
            assert r1.headers["X-GW-Model"] == "mock-large"
            assert r1.headers["X-GW-Route-Reason"] == "override"

            # 2. Same prompt & model="auto" without override -> routes cheap ("fast") -> MUST MISS!
            r2 = await client.post("/v1/chat/completions", json=req_body)
            assert r2.status_code == 200
            assert r2.headers["X-GW-Cache"] == "MISS"
            assert r2.headers["X-GW-Model"] == "mock-small"
            assert r2.headers["X-GW-Route-Reason"] == "default"

            # 3. Repeat auto cheap -> HIT-EXACT serving mock-small
            r3 = await client.post("/v1/chat/completions", json=req_body)
            assert r3.status_code == 200
            assert r3.headers["X-GW-Cache"] == "HIT-EXACT"
            assert r3.headers["X-GW-Provider"] == "cache"
            assert r3.headers["X-GW-Model"] == "mock-small"
            assert r3.headers["X-GW-Route-Reason"] == "default"

            # 4. Repeat X-GW-Route: strong -> HIT-EXACT serving mock-large
            r4 = await client.post(
                "/v1/chat/completions",
                headers={"X-GW-Route": "strong"},
                json=req_body,
            )
            assert r4.status_code == 200
            assert r4.headers["X-GW-Cache"] == "HIT-EXACT"
            assert r4.headers["X-GW-Provider"] == "cache"
            assert r4.headers["X-GW-Model"] == "mock-large"
            assert r4.headers["X-GW-Route-Reason"] == "override"
    finally:
        await http_client.aclose()

    assert observed_models == ["mock-large", "mock-small"]
    assert lookup_sem_aliases == ["strong", "fast"]
    assert stored_sem_aliases == ["strong", "fast"]
