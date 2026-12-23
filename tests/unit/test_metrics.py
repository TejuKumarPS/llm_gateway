"""Unit tests for Prometheus metrics exposition, auth protection, and label cardinality."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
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
from app.db.log_writer import (
    DroppedLogsCounter,
    RequestLogWriter,
    _MonotonicCounter,
    make_log_entry,
)
from app.main import create_app
from app.metrics import GatewayMetrics
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app
from tests.unit.test_ratelimit import _InMemoryBucketRedis


def _sample_value(
    families: dict[str, Any],
    metric_name: str,
    labels: dict[str, str] | None = None,
) -> float:
    base_name = metric_name
    for suffix in ("_total", "_count", "_sum", "_bucket"):
        if base_name.endswith(suffix):
            base_name = base_name.removesuffix(suffix)
            break
    family = families.get(metric_name) or families[base_name]
    target_labels = labels or {}
    for sample in family.samples:
        if sample.name == metric_name and sample.labels == target_labels:
            return float(sample.value)
    available = [s.labels for s in family.samples]
    raise KeyError(f"Sample {metric_name}{target_labels} not found in {available}")


def test_metrics_requires_admin_token_by_default_and_allows_public_override() -> None:
    admin_token = "metrics-admin-secret-token"
    protected_app = create_app(
        settings=Settings(_env_file=None, admin_token=admin_token, metrics_public=False),
        log_writer=RequestLogWriter(None),
    )
    with TestClient(protected_app) as client:
        assert client.get("/metrics").status_code == 401
        assert (
            client.get("/metrics", headers={"Authorization": "Bearer wrong-token"}).status_code
            == 401
        )
        ok = client.get("/metrics", headers={"Authorization": f"Bearer {admin_token}"})
        assert ok.status_code == 200
        assert ok.headers["content-type"].startswith("text/plain")
        assert "gw_requests_total" in ok.text

    public_app = create_app(
        settings=Settings(_env_file=None, admin_token=admin_token, metrics_public=True),
        log_writer=RequestLogWriter(None),
    )
    with TestClient(public_app) as client:
        ok_pub = client.get("/metrics")
        assert ok_pub.status_code == 200
        assert "gw_requests_total" in ok_pub.text


async def test_metrics_records_mix_of_success_429_upstream_error_and_bounds_labels() -> None:
    admin_token = "metrics-admin-secret-token"
    key_id = uuid.UUID("11111111-2222-3333-4444-555555555555")
    key = AuthenticatedKey(
        id=key_id,
        name="metrics-key",
        key_prefix="gw_live_metrics",
        rpm_limit=3,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="metrics-ns",
        is_active=True,
    )

    fail_upstream = False
    mock_ok_app = create_mock_app(MockSettings(output_tokens=5))
    mock_err_app = create_mock_app(MockSettings(error_rate=1.0, error_status_code=500))

    class _SwitchTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.ok_t = httpx.ASGITransport(app=mock_ok_app)
            self.err_t = httpx.ASGITransport(app=mock_err_app)

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            target = self.err_t if fail_upstream else self.ok_t
            return await target.handle_async_request(request)

    http_client = httpx.AsyncClient(transport=_SwitchTransport())
    fake_redis = _InMemoryBucketRedis(now_ms=1_700_000_000_000)
    single_mock_models = ModelsConfig(
        providers={"mock": ProviderConfig(supports_stream_usage=True)},
        aliases={
            "fast": AliasConfig(
                candidates=[CandidateConfig(provider="mock", model="mock-small")]
            )
        },
    )
    app = create_app(
        settings=Settings(_env_file=None, admin_token=admin_token),
        models_config=single_mock_models,
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    app.dependency_overrides[require_api_key] = lambda: key

    secret_prompt = "SECRET_USER_PROMPT_DO_NOT_LEAK"
    custom_req_id = "custom-trace-req-id-999"
    unknown_model = "attacker-arbitrary-model-name-98765"

    try:
        with TestClient(app) as client:
            # 1. Two successful non-streaming requests (uses 2 of 3 RPM)
            for _ in range(2):
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "fast",
                        "messages": [{"role": "user", "content": secret_prompt}],
                    },
                    headers={"X-Request-Id": custom_req_id},
                )
                assert r.status_code == 200

            # 2. One successful streaming request (uses 3rd RPM)
            r_stream = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": secret_prompt}],
                    "stream": True,
                },
                headers={"X-Request-Id": custom_req_id},
            )
            assert r_stream.status_code == 200

            # 3. Rate-limited request (4th request within same ms -> 429 rpm)
            r_429 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": secret_prompt}]},
            )
            assert r_429.status_code == 429

            # Advance clock 60s so RPM refills, then test upstream 502 and unknown model 400
            fake_redis.now_ms += 60_000
            fail_upstream = True
            r_502 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": secret_prompt}]},
            )
            assert r_502.status_code == 502

            fail_upstream = False
            r_unknown = client.post(
                "/v1/chat/completions",
                json={
                    "model": unknown_model,
                    "messages": [{"role": "user", "content": secret_prompt}],
                },
            )
            assert r_unknown.status_code == 400

            # Scrape /metrics
            scrape = client.get(
                "/metrics", headers={"Authorization": f"Bearer {admin_token}"}
            )
            assert scrape.status_code == 200
            metrics_text = scrape.text

        # High-cardinality values must NEVER appear anywhere in metrics exposition
        assert str(key_id) not in metrics_text
        assert custom_req_id not in metrics_text
        assert secret_prompt not in metrics_text
        assert unknown_model not in metrics_text

        families = {f.name: f for f in text_string_to_metric_families(metrics_text)}
        assert "gw_circuit_state" in families

        # Exact request counter assertions (prometheus_client strips `_total` from family.name)
        assert (
            _sample_value(
                families,
                "gw_requests_total",
                {"status": "200", "cache": "BYPASS", "provider": "mock", "model": "fast"},
            )
            == 3.0
        )
        assert (
            _sample_value(
                families,
                "gw_requests_total",
                {"status": "429", "cache": "BYPASS", "provider": "none", "model": "fast"},
            )
            == 1.0
        )
        assert (
            _sample_value(
                families,
                "gw_requests_total",
                {"status": "502", "cache": "BYPASS", "provider": "mock", "model": "fast"},
            )
            == 1.0
        )
        assert (
            _sample_value(
                families,
                "gw_requests_total",
                {"status": "400", "cache": "BYPASS", "provider": "none", "model": "unknown"},
            )
            == 1.0
        )

        # Rate limit & upstream error counters
        assert (
            _sample_value(families, "gw_rate_limited_total", {"reason": "rpm"}) == 1.0
        )
        assert (
            _sample_value(
                families,
                "gw_upstream_errors_total",
                {"provider": "mock", "type": "upstream_error"},
            )
            == 1.0
        )

        # Tokens & cost counters (3 successful requests: 1 word prompt + 5 output tokens each)
        assert (
            _sample_value(
                families, "gw_tokens_total", {"direction": "prompt", "model": "fast"}
            )
            == 3.0
        )
        assert (
            _sample_value(
                families, "gw_tokens_total", {"direction": "completion", "model": "fast"}
            )
            == 15.0
        )
        assert _sample_value(families, "gw_cost_usd_total", {"model": "fast"}) > 0.0
        for token_sample in families["gw_tokens"].samples:
            assert set(token_sample.labels.keys()) == {"direction", "model"}

        # Histogram counts & explicit buckets
        assert _sample_value(families, "gw_request_duration_seconds_count") == 6.0
        assert _sample_value(families, "gw_overhead_seconds_count") == 6.0
        assert _sample_value(families, "gw_ttfb_seconds_count") == 1.0

        overhead_les = {
            s.labels["le"]
            for s in families["gw_overhead_seconds"].samples
            if s.name == "gw_overhead_seconds_bucket"
        }
        assert {"0.001", "0.005", "0.01"}.issubset(overhead_les)

        duration_les = {
            s.labels["le"]
            for s in families["gw_request_duration_seconds"].samples
            if s.name == "gw_request_duration_seconds_bucket"
        }
        assert "60.0" in duration_les
    finally:
        await http_client.aclose()


async def test_resilience_counters_are_exposed_in_metrics() -> None:
    admin_token = "metrics-admin-secret-token"
    metrics = GatewayMetrics()

    class _AlwaysFailSession:
        def add_all(self, _objs: list[Any]) -> None:
            return None

        async def commit(self) -> None:
            raise OSError("DB down")

        async def __aenter__(self) -> "_AlwaysFailSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    class _DownRedis:
        async def eval(self, *_args: object) -> list[int]:
            raise RedisConnectionError("Redis down")

        async def aclose(self) -> None:
            return None

    writer = RequestLogWriter(
        lambda: _AlwaysFailSession(),  # type: ignore[arg-type]
        maxsize=1,
        batch_size=1,
        flush_interval=0.01,
        max_write_retries=0,
        retry_backoff_seconds=0.0,
        dropped_counter=DroppedLogsCounter(on_inc=metrics.inc_log_dropped),
        failed_writes_counter=_MonotonicCounter(on_inc=metrics.inc_log_write_failed),
    )

    mock_app = create_mock_app(MockSettings(output_tokens=2))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(_env_file=None, admin_token=admin_token),
        http_client=http_client,
        redis_client=_DownRedis(),  # type: ignore[arg-type]
        log_writer=writer,
        metrics=metrics,
    )

    # Enqueue 2 entries directly when maxsize=1 -> 1 queued (will fail DB write), 1 dropped!
    def _entry() -> Any:
        from decimal import Decimal

        return make_log_entry(
            request_id=None,
            api_key_id=uuid.uuid4(),
            requested_model="fast",
            resolved_provider="mock",
            resolved_model="mock-small",
            route_reason="direct",
            cache_status="MISS",
            status_code=200,
            stream=False,
            prompt_tokens=1,
            completion_tokens=1,
            tokens_estimated=False,
            cost_usd=Decimal("0"),
            latency_ms=1.0,
        )

    assert writer.enqueue(_entry()) is True
    assert writer.enqueue(_entry()) is False  # dropped_logs_counter += 1

    # Also trigger 1 rate-limiter fail-open event
    key = AuthenticatedKey(
        id=uuid.uuid4(),
        name="fail-open-key",
        key_prefix="gw_live_fo",
        rpm_limit=10,
        tpm_limit=0,
        daily_budget_usd=None,
        cache_namespace="fo",
        is_active=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        with TestClient(app) as client:
            r = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
            await asyncio.sleep(0.05)

            scrape = client.get(
                "/metrics", headers={"Authorization": f"Bearer {admin_token}"}
            )
            assert scrape.status_code == 200
            families = {f.name: f for f in text_string_to_metric_families(scrape.text)}

        assert _sample_value(families, "gw_log_dropped_total") >= 1.0
        assert _sample_value(families, "gw_log_write_failed_total") >= 1.0
        assert _sample_value(families, "gw_rate_limit_fail_open_total") == 1.0
    finally:
        await writer.stop()
        await http_client.aclose()


async def test_streaming_termination_modes_record_metrics_exactly_once() -> None:
    admin_token = "metrics-admin-secret-token"
    mode = "pre_error"
    gate = asyncio.Event()

    class _MidErrStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"hi"},'
                b'"finish_reason":null}]}\n\n'
            )
            raise httpx.ReadError("mid-stream socket drop")

    class _MissingDoneStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"partial"},'
                b'"finish_reason":null}]}\n\n'
            )

    class _GatedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"hello"},'
                b'"finish_reason":null}]}\n\n'
            )
            await asyncio.wait_for(gate.wait(), timeout=2.0)

    def handler(_request: httpx.Request) -> httpx.Response:
        if mode == "pre_error":
            return httpx.Response(500, json={"error": {"message": "upstream 500"}})
        if mode == "mid_error":
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=_MidErrStream()
            )
        if mode == "missing_done":
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=_MissingDoneStream()
            )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_GatedStream()
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    single_mock_models = ModelsConfig(
        providers={"mock": ProviderConfig(supports_stream_usage=True)},
        aliases={
            "fast": AliasConfig(
                candidates=[CandidateConfig(provider="mock", model="mock-small")]
            )
        },
    )
    app = create_app(
        settings=Settings(_env_file=None, admin_token=admin_token),
        models_config=single_mock_models,
        http_client=http_client,
        log_writer=RequestLogWriter(None),
    )
    key = AuthenticatedKey(
        id=uuid.uuid4(),
        name="stream-term-key",
        key_prefix="gw_live_st",
        rpm_limit=0,
        tpm_limit=0,
        daily_budget_usd=None,
        cache_namespace="st",
        is_active=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as client:
            # 1. Pre-stream upstream error -> 502 + upstream_error (once)
            mode = "pre_error"
            r_pre = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert r_pre.status_code == 502

            # 2. Mid-stream upstream error -> 200 + stream_interrupted (once)
            mode = "mid_error"
            r_mid = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert r_mid.status_code == 200
            assert "stream_interrupted" in r_mid.text

            # 3. Missing [DONE] -> 200 + missing_done (once)
            mode = "missing_done"
            r_nodone = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert r_nodone.status_code == 200
            assert "stream_incomplete" in r_nodone.text

        # 4. Client disconnect mid-stream -> 200 once, NO upstream error recorded
        mode = "disconnect"
        body = json.dumps(
            {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        ).encode()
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
        recv_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        await recv_q.put({"type": "http.request", "body": body, "more_body": False})
        send_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        async def receive() -> dict[str, Any]:
            return await recv_q.get()

        async def send(msg: dict[str, Any]) -> None:
            await send_q.put(msg)

        app_task = asyncio.create_task(app(scope, receive, send))
        start_msg = await asyncio.wait_for(send_q.get(), timeout=2.0)
        assert start_msg["status"] == 200
        first_chunk = await asyncio.wait_for(send_q.get(), timeout=2.0)
        assert b"hello" in first_chunk["body"]
        await recv_q.put({"type": "http.disconnect"})
        await asyncio.wait_for(app_task, timeout=2.0)

        # Scrape /metrics and assert exact counts with zero double counting
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as client:
            scrape = await client.get(
                "/metrics", headers={"Authorization": f"Bearer {admin_token}"}
            )
            assert scrape.status_code == 200
            families = {f.name: f for f in text_string_to_metric_families(scrape.text)}

        assert (
            _sample_value(
                families,
                "gw_requests_total",
                {"status": "502", "cache": "BYPASS", "provider": "mock", "model": "fast"},
            )
            == 1.0
        )
        # Mid-error (1) + missing [DONE] (1) + client disconnect (1) = 3
        assert (
            _sample_value(
                families,
                "gw_requests_total",
                {"status": "200", "cache": "BYPASS", "provider": "mock", "model": "fast"},
            )
            == 3.0
        )
        assert (
            _sample_value(
                families,
                "gw_upstream_errors_total",
                {"provider": "mock", "type": "upstream_error"},
            )
            == 1.0
        )
        assert (
            _sample_value(
                families,
                "gw_upstream_errors_total",
                {"provider": "mock", "type": "stream_interrupted"},
            )
            == 1.0
        )
        assert (
            _sample_value(
                families,
                "gw_upstream_errors_total",
                {"provider": "mock", "type": "missing_done"},
            )
            == 1.0
        )
        total_upstream_errors = sum(
            float(s.value)
            for s in families["gw_upstream_errors"].samples
            if s.name == "gw_upstream_errors_total"
        )
        assert total_upstream_errors == 3.0
    finally:
        gate.set()
        await http_client.aclose()


async def test_metrics_exception_is_caught_and_never_turns_request_into_500(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    metrics = GatewayMetrics()

    def _boom(*_args: object, **_kwargs: object) -> Any:
        raise RuntimeError("prometheus label explosion")

    monkeypatch.setattr(metrics.requests_total, "labels", _boom)
    monkeypatch.setattr(metrics.tokens_total, "labels", _boom)

    mock_app = create_mock_app(MockSettings(output_tokens=3))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="metrics-admin-secret-token"),
        http_client=http_client,
        log_writer=RequestLogWriter(None),
        metrics=metrics,
    )
    key = AuthenticatedKey(
        id=uuid.uuid4(),
        name="err-safe-key",
        key_prefix="gw_live_safe",
        rpm_limit=0,
        tpm_limit=0,
        daily_budget_usd=None,
        cache_namespace="safe",
        is_active=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200
    finally:
        await http_client.aclose()

    out = capsys.readouterr().out
    records = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert any(r.get("event") == "metrics_record_failed" for r in records)
