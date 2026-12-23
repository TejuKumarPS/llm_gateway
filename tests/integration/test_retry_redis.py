"""Integration tests for S17 retries with real Redis TPM bucket and mock error sequence."""

import time
import uuid

import httpx
from prometheus_client.parser import text_string_to_metric_families
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import Settings
from app.db.log_writer import RequestLogWriter
from app.main import create_app
from app.metrics import GatewayMetrics
from app.pipeline.ratelimit import tpm_bucket_key
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


def _metric_total(metrics_text: str, metric_name: str, labels: dict[str, str]) -> float:
    families = {f.name: f for f in text_string_to_metric_families(metrics_text)}
    base = metric_name.removesuffix("_total")
    family = families.get(metric_name) or families.get(base)
    if family is None:
        return 0.0
    for sample in family.samples:
        if sample.name == metric_name and sample.labels == labels:
            return float(sample.value)
    return 0.0


async def test_real_redis_tpm_bucket_is_exact_after_retried_request(real_redis: Redis) -> None:
    """Verify real Redis TPM bucket reserves once & refunds once on retry success + failure."""
    key_id = uuid.uuid4()
    tpm_key = tpm_bucket_key(key_id)
    tpm_limit = 1000
    auth_key = AuthenticatedKey(
        id=key_id,
        name="retry-redis-tpm",
        key_prefix="gw_live_rtrpm",
        rpm_limit=100,
        tpm_limit=tpm_limit,
        daily_budget_usd=None,
        cache_namespace="retry-redis-tpm",
        is_active=True,
    )

    attempt = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        # Attempt 1 fails -> retry 1 succeeds (total usage = 14)
        # Attempts 3..5 fail -> 502 exhausted (actual usage = 0)
        if attempt in {1, 3, 4, 5}:
            return httpx.Response(503, json={"error": {"message": "transient"}})
        return httpx.Response(
            200,
            json={
                "id": "r1",
                "object": "chat.completion",
                "created": 1700000001,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 6, "completion_tokens": 8, "total_tokens": 14},
            },
        )

    upstream_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fake_sleep_calls: list[float] = []

    async def instant_sleep(delay: float) -> None:
        fake_sleep_calls.append(delay)

    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="retry-integ-admin-token",
            upstream_max_retries=2,
            upstream_retry_budget_min_allowance=5,
        ),
        http_client=upstream_client,
        redis_client=real_redis,
        log_writer=RequestLogWriter(None),
        retry_sleep=instant_sleep,
        retry_rng=lambda: 0.5,
    )
    app.dependency_overrides[require_api_key] = lambda: auth_key

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            ok_resp = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 200,
                },
            )
            assert ok_resp.status_code == 200
            assert int(ok_resp.headers["X-RateLimit-Remaining-Tokens"]) == 986
            raw_after_ok = await real_redis.hget(tpm_key, "tokens")
            assert raw_after_ok is not None
            # Single attempt's 14 tokens deducted once (+ tiny ms refill); never double-deducted
            assert 986.0 <= float(raw_after_ok) < 987.0

            fail_resp = await api.post(
                "/v1/chat/completions",
                headers={"X-GW-Fallback": "off"},
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 200,
                },
            )
            assert fail_resp.status_code == 502
            raw_after_fail = await real_redis.hget(tpm_key, "tokens")
            assert raw_after_fail is not None
            assert 986.0 <= float(raw_after_fail) < 987.5
    finally:
        await upstream_client.aclose()

    assert attempt == 5
    assert len(fake_sleep_calls) == 3  # 1 retry on first req + 2 retries on second req


async def test_mock_server_error_sequence_with_retries_and_real_redis(real_redis: Redis) -> None:
    """Drive retries deterministically via MOCK_ERROR_SEQUENCE='fail,fail,ok' + real Redis."""
    key_id = uuid.uuid4()
    tpm_key = tpm_bucket_key(key_id)
    tpm_limit = 5000
    auth_key = AuthenticatedKey(
        id=key_id,
        name="mock-err-seq",
        key_prefix="gw_live_mockseq",
        rpm_limit=200,
        tpm_limit=tpm_limit,
        daily_budget_usd=None,
        cache_namespace="mock-err-seq",
        is_active=True,
    )

    mock_app = create_mock_app(
        MockSettings(output_tokens=10, error_sequence="fail,fail,ok", error_status_code=503)
    )
    upstream_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    metrics = GatewayMetrics()

    async def instant_sleep(_delay: float) -> None:
        return None

    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="retry-integ-admin-token",
            upstream_max_retries=2,
            upstream_retry_budget_ratio=1.0,
            upstream_retry_budget_min_allowance=6,
        ),
        http_client=upstream_client,
        redis_client=real_redis,
        log_writer=RequestLogWriter(None),
        metrics=metrics,
        retry_sleep=instant_sleep,
        retry_rng=lambda: 0.5,
    )
    app.dependency_overrides[require_api_key] = lambda: auth_key

    t_start = time.monotonic()
    total_tokens_consumed = 0
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            for idx in range(3):
                resp = await api.post(
                    "/v1/chat/completions",
                    json={
                        "model": "fast",
                        "messages": [{"role": "user", "content": f"prompt number {idx}"}],
                        "max_tokens": 50,
                    },
                )
                assert resp.status_code == 200
                total_tokens_consumed += int(resp.json()["usage"]["total_tokens"])
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer retry-integ-admin-token"},
                )
            ).text
    finally:
        await upstream_client.aclose()

    elapsed_s = max(0.05, time.monotonic() - t_start)
    retries_fired = _metric_total(m_text, "gw_retries_total", {"provider": "mock", "reason": "5xx"})
    assert retries_fired == 6.0  # 3 requests * 2 retries each on deterministic 'fail,fail,ok'
    raw_tokens = await real_redis.hget(tpm_key, "tokens")
    assert raw_tokens is not None
    expected_floor = tpm_limit - total_tokens_consumed
    max_refill = (elapsed_s + 0.1) * (tpm_limit / 60.0)
    assert expected_floor <= float(raw_tokens) <= expected_floor + max_refill


async def test_real_redis_tpm_and_dual_mock_services_fallback(real_redis: Redis) -> None:
    """Primary mock scripted fail,fail,fail -> mock_b answers with exact real-Redis TPM."""
    key_id = uuid.uuid4()
    tpm_key = tpm_bucket_key(key_id)
    tpm_limit = 1000
    auth_key = AuthenticatedKey(
        id=key_id,
        name="dual-mock-fallback",
        key_prefix="gw_live_dualfb",
        rpm_limit=100,
        tpm_limit=tpm_limit,
        daily_budget_usd=None,
        cache_namespace="dual-mock-fb",
        is_active=True,
    )

    mock_primary = create_mock_app(
        MockSettings(output_tokens=10, error_sequence="fail,fail,fail", error_status_code=503)
    )
    mock_secondary = create_mock_app(MockSettings(output_tokens=12, error_rate=0.0))
    transport_primary = httpx.ASGITransport(app=mock_primary)
    transport_secondary = httpx.ASGITransport(app=mock_secondary)

    async def dual_host_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mock-llm-b":
            return await transport_secondary.handle_async_request(request)
        return await transport_primary.handle_async_request(request)

    upstream_client = httpx.AsyncClient(transport=httpx.MockTransport(dual_host_handler))
    metrics = GatewayMetrics()

    async def instant_sleep(_delay: float) -> None:
        return None

    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="dual-mock-admin-secret",
            upstream_max_retries=2,
            upstream_retry_budget_ratio=1.0,
            upstream_retry_budget_min_allowance=5,
        ),
        http_client=upstream_client,
        redis_client=real_redis,
        log_writer=RequestLogWriter(None),
        metrics=metrics,
        retry_sleep=instant_sleep,
        retry_rng=lambda: 0.5,
    )
    app.dependency_overrides[require_api_key] = lambda: auth_key

    t_start = time.monotonic()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
        ) as api:
            resp = await api.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hello fallback world"}],
                    "max_tokens": 100,
                },
            )
            m_text = (
                await api.get(
                    "/metrics",
                    headers={"Authorization": "Bearer dual-mock-admin-secret"},
                )
            ).text
    finally:
        await upstream_client.aclose()

    elapsed_s = max(0.05, time.monotonic() - t_start)
    assert resp.status_code == 200
    assert resp.headers["X-GW-Provider"] == "mock_b"
    assert resp.headers["X-GW-Model"] == "mock-small"
    used_tokens = int(resp.json()["usage"]["total_tokens"])
    assert int(resp.json()["usage"]["completion_tokens"]) == 12

    raw_tokens = await real_redis.hget(tpm_key, "tokens")
    assert raw_tokens is not None
    expected_floor = tpm_limit - used_tokens
    max_refill = (elapsed_s + 0.1) * (tpm_limit / 60.0)
    assert expected_floor <= float(raw_tokens) <= expected_floor + max_refill

    assert (
        _metric_total(
            m_text,
            "gw_fallbacks_total",
            {"from_provider": "mock", "to_provider": "mock_b", "reason": "5xx"},
        )
        == 1.0
    )
    assert _metric_total(m_text, "gw_retries_total", {"provider": "mock", "reason": "5xx"}) == 2.0

