"""Unit tests for pricing.yaml, include_usage injection/stripping, and async log writer."""

import asyncio
import gc
import json
import sys
import uuid
import warnings
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import (
    AliasConfig,
    CandidateConfig,
    ModelsConfig,
    ProviderConfig,
    Settings,
    load_models_config,
    load_pricing_config,
)
from app.db.log_writer import (
    DroppedLogsCounter,
    RequestLogWriter,
    failed_log_writes_counter,
    make_log_entry,
)
from app.db.models import RequestLog
from app.db.session import get_db_session
from app.main import create_app
from app.pipeline.ratelimit import RPMRateLimiter
from tests.unit.test_ratelimit import _InMemoryBucketRedis


def test_pricing_yaml_has_sources_dates_virtual_labels_and_exact_math() -> None:
    pricing = load_pricing_config("config/pricing.yaml")
    assert "mock-small" in pricing.models
    assert "mock-large" in pricing.models
    for name, entry in pricing.models.items():
        assert entry.source_url.startswith("https://"), f"Missing source_url on {name}"
        assert entry.effective_date, f"Missing effective_date on {name}"
        assert entry.billing_label, f"Missing billing_label on {name}"
        assert entry.verified is False
        assert entry.verified_on is None
        assert "unverified" in entry.billing_label.lower()

    assert pricing.models["mock-small"].is_virtual is True
    assert "virtual" in pricing.models["mock-small"].billing_label.lower()
    assert pricing.models["mock-large"].is_virtual is True

    # 1,000 prompt tokens @ $0.15/1M + 2,000 completion tokens @ $0.60/1M
    # = 0.00015 + 0.00120 = 0.00135 USD
    cost = pricing.compute_cost_usd("mock-small", 1000, 2000)
    assert cost == Decimal("0.0013500000")
    assert pricing.compute_cost_usd("unknown-model", 100, 100) == Decimal("0")


def test_models_yaml_provider_stream_usage_flags() -> None:
    models = load_models_config("config/models.yaml")
    assert models.supports_stream_usage("mock") is True
    assert models.supports_stream_usage("openai") is True
    assert models.supports_stream_usage("groq") is False
    assert models.supports_stream_usage("unknown-vendor") is False


def test_request_log_model_has_no_prompt_or_response_columns() -> None:
    col_names = set(RequestLog.__table__.columns.keys())
    assert "prompt" not in col_names
    assert "messages" not in col_names
    assert "response" not in col_names
    assert "content" not in col_names
    expected_cols = {
        "id",
        "ts",
        "api_key_id",
        "requested_model",
        "resolved_provider",
        "resolved_model",
        "route_reason",
        "cache_status",
        "similarity_score",
        "status_code",
        "stream",
        "prompt_tokens",
        "completion_tokens",
        "tokens_estimated",
        "cost_usd",
        "latency_ms",
        "ttfb_ms",
        "retries",
        "fallback_used",
        "attempted_candidates",
        "error_type",
    }
    assert expected_cols == col_names


async def test_log_writer_bounded_queue_drops_newest_and_flushes_on_shutdown() -> None:
    persisted: list[RequestLog] = []

    class _FakeSession:
        def add_all(self, objs: list[RequestLog]) -> None:
            persisted.extend(objs)

        async def commit(self) -> None:
            return None

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    counter = DroppedLogsCounter()
    writer = RequestLogWriter(
        lambda: _FakeSession(),  # type: ignore[arg-type]
        maxsize=2,
        batch_size=10,
        flush_interval=1.0,
        dropped_counter=counter,
    )

    def _entry(tag: str) -> Any:
        return make_log_entry(
            request_id=tag,
            api_key_id=uuid.uuid4(),
            requested_model="fast",
            resolved_provider="mock",
            resolved_model="mock-small",
            route_reason="direct",
            cache_status="MISS",
            status_code=200,
            stream=False,
            prompt_tokens=10,
            completion_tokens=20,
            tokens_estimated=False,
            cost_usd=Decimal("0.0000135"),
            latency_ms=4.2,
        )

    assert writer.enqueue(_entry("req-1")) is True
    assert writer.enqueue(_entry("req-2")) is True
    # Queue is full (maxsize=2): 3rd entry is dropped (newest), counter increments, non-blocking
    assert writer.enqueue(_entry("req-3")) is False
    assert counter.value == 1
    assert writer.qsize == 2

    # Start worker and immediately stop -> remaining 2 entries MUST flush on shutdown
    writer.start()
    await writer.stop()
    assert len(persisted) == 2
    assert persisted[0].id == _entry("req-1").id
    assert persisted[1].id == _entry("req-2").id


async def test_include_usage_injection_and_stripping_per_provider() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        chunks = [
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
            b'"model":"m","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}\n\n',
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
            b'"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        ]
        if include_usage:
            chunks.append(
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n'
            )
        chunks.append(b"data: [DONE]\n\n")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"".join(chunks),
        )

    persisted: list[RequestLog] = []

    class _FakeSession:
        def add_all(self, objs: list[RequestLog]) -> None:
            persisted.extend(objs)

        async def commit(self) -> None:
            return None

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    models = ModelsConfig(
        providers={
            "openai": ProviderConfig(supports_stream_usage=True),
            "groq": ProviderConfig(supports_stream_usage=False),
        },
        aliases={
            "openai-alias": AliasConfig(
                candidates=[CandidateConfig(provider="openai", model="gpt-4o-mini")]
            ),
            "groq-alias": AliasConfig(
                candidates=[CandidateConfig(provider="groq", model="llama-3.1-8b-instant")]
            ),
        },
    )
    settings = Settings(
        _env_file=None,
        provider_openai_api_key="sk-test",
        provider_groq_api_key="gsk-test",
    )
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=settings,
        models_config=models,
        http_client=http_client,
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
    )
    key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000201"),
        name="stream-usage-key",
        key_prefix="gw_live_su",
        rpm_limit=0,
        tpm_limit=0,
        daily_budget_usd=None,
        cache_namespace="su",
        is_active=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway.test",
            ) as client:
                # 1. OpenAI (supports_stream_usage=True), client did NOT ask for usage:
                #    gateway injects include_usage=True upstream, strips usage chunk for client,
                #    and logs exact usage (tokens_estimated=False).
                r1 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "openai-alias",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    },
                )
                assert r1.status_code == 200
                assert '"usage"' not in r1.text
                assert "data: [DONE]" in r1.text

                # 2. OpenAI (supports_stream_usage=True), client DID ask for usage:
                #    gateway passes raw bytes through including usage chunk.
                r2 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "openai-alias",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                assert r2.status_code == 200
                assert '"usage"' in r2.text

                # 3. Groq (supports_stream_usage=False), client did NOT ask for usage:
                #    gateway does NOT inject stream_options, estimates tokens via tiktoken.
                r3 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "groq-alias",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    },
                )
                assert r3.status_code == 200
                assert '"usage"' not in r3.text
            await asyncio.sleep(0.05)

        assert captured_payloads[0]["stream_options"] == {"include_usage": True}
        assert captured_payloads[1]["stream_options"] == {"include_usage": True}
        assert "stream_options" not in captured_payloads[2]

        assert len(persisted) == 3
        assert persisted[0].tokens_estimated is False
        assert persisted[0].prompt_tokens == 10
        assert persisted[0].completion_tokens == 5
        assert persisted[1].tokens_estimated is False
        assert persisted[2].tokens_estimated is True
    finally:
        await http_client.aclose()


def test_admin_usage_rejects_invalid_query_params() -> None:
    app = create_app(
        settings=Settings(_env_file=None, admin_token="usage-admin-secret-token"),
        log_writer=RequestLogWriter(None),
    )

    class _NoopSession:
        async def __aenter__(self) -> "_NoopSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    async def _override_db() -> Any:
        yield _NoopSession()

    app.dependency_overrides[get_db_session] = _override_db
    headers = {"Authorization": "Bearer usage-admin-secret-token"}

    with TestClient(app) as client:
        bad_uuid = client.get("/admin/usage?key_id=not-a-uuid", headers=headers)
        assert bad_uuid.status_code == 400
        assert bad_uuid.json()["error"]["code"] == "invalid_key_id"

        bad_ts = client.get("/admin/usage?from=not-a-date", headers=headers)
        assert bad_ts.status_code == 400
        assert bad_ts.json()["error"]["code"] == "invalid_timestamp"


@pytest.mark.parametrize(
    "split_chunks",
    [
        # Split mid-JSON inside the usage frame
        [
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
            b'"model":"m","choices":[{"index":0,"delta":{"content":"hi"},'
            b'"finish_reason":"stop"}]}\n\n',
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
            b'"choices":[],',
            b'"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}\n\n'
            b"data: [DONE]\n\n",
        ],
        # Split right in the middle of the "data:" prefix
        [
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
            b'"model":"m","choices":[{"index":0,"delta":{"content":"hi"},'
            b'"finish_reason":"stop"}]}\n\n',
            b"da",
            b'ta: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
            b'"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,'
            b'"total_tokens":6}}\n\ndata: [DONE]\n\n',
        ],
    ],
)
async def test_split_usage_sse_frame_stripped_or_forwarded_completely(
    split_chunks: list[bytes],
) -> None:
    class _SplitStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            for part in split_chunks:
                yield part

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SplitStream(),
        )

    persisted: list[RequestLog] = []

    class _FakeSession:
        def add_all(self, objs: list[RequestLog]) -> None:
            persisted.extend(objs)

        async def commit(self) -> None:
            return None

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    models = ModelsConfig(
        providers={"openai": ProviderConfig(supports_stream_usage=True)},
        aliases={
            "smart": AliasConfig(
                candidates=[CandidateConfig(provider="openai", model="gpt-4o-mini")]
            )
        },
    )
    settings = Settings(_env_file=None, provider_openai_api_key="sk-test")
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=settings,
        models_config=models,
        http_client=http_client,
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
    )
    key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000202"),
        name="split-sse-key",
        key_prefix="gw_live_split",
        rpm_limit=0,
        tpm_limit=0,
        daily_budget_usd=None,
        cache_namespace="split",
        is_active=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway.test",
            ) as client:
                # Client did NOT ask for usage -> split frame must be stripped completely
                stripped_resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "smart",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                    },
                )
                assert stripped_resp.status_code == 200
                stripped_body = stripped_resp.text
                assert '"usage"' not in stripped_body
                assert "\ndata\n" not in stripped_body
                assert stripped_body.endswith("data: [DONE]\n\n")

                # Client DID ask for usage -> split frame must be forwarded completely
                fwd_resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "smart",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                assert fwd_resp.status_code == 200
                fwd_body = fwd_resp.text
                assert '"total_tokens":6' in fwd_body
                assert fwd_body.endswith("data: [DONE]\n\n")
            await asyncio.sleep(0.05)

        assert len(persisted) == 2
        assert persisted[0].tokens_estimated is False
        assert persisted[0].prompt_tokens == 4
        assert persisted[0].completion_tokens == 2
    finally:
        await http_client.aclose()


async def test_log_writer_retries_with_backoff_and_tracks_failed_log_writes() -> None:
    attempts = 0
    fail_mode = True
    persisted: list[RequestLog] = []

    class _FlakySession:
        def __init__(self) -> None:
            self._pending: list[RequestLog] = []

        def add_all(self, objs: list[RequestLog]) -> None:
            self._pending.extend(objs)

        async def commit(self) -> None:
            nonlocal attempts
            attempts += 1
            if fail_mode:
                raise OSError("Postgres connection refused")
            persisted.extend(self._pending)

        async def __aenter__(self) -> "_FlakySession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    failed_counter = type(failed_log_writes_counter)()
    writer = RequestLogWriter(
        lambda: _FlakySession(),  # type: ignore[arg-type]
        maxsize=10,
        batch_size=10,
        flush_interval=0.02,
        max_write_retries=2,
        retry_backoff_seconds=0.01,
        failed_writes_counter=failed_counter,
    )

    def _entry(tag: str) -> Any:
        return make_log_entry(
            request_id=tag,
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

    writer.start()
    try:
        # 1. Persistent DB outage: retries 1 + 2 = 3 attempts, drops batch, counts 2 failed writes
        assert writer.enqueue(_entry("drop-1")) is True
        assert writer.enqueue(_entry("drop-2")) is True
        await asyncio.sleep(0.15)
        assert attempts == 3
        assert failed_counter.value == 2
        assert len(persisted) == 0

        # 2. DB recovers: worker did NOT crash and drains subsequent entries
        fail_mode = False
        assert writer.enqueue(_entry("ok-1")) is True
        await asyncio.sleep(0.08)
        assert len(persisted) == 1
        assert persisted[0].id == _entry("ok-1").id
        assert failed_counter.value == 2
    finally:
        await writer.stop()


async def test_429_and_upstream_502_responses_are_logged_with_status_code() -> None:
    persisted: list[RequestLog] = []

    class _FakeSession:
        def add_all(self, objs: list[RequestLog]) -> None:
            persisted.extend(objs)

        async def commit(self) -> None:
            return None

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    def failing_upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "upstream down"}})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_upstream))
    fake_redis = _InMemoryBucketRedis()
    app = create_app(
        settings=Settings(_env_file=None, admin_token="log-err-admin-secret-token"),
        http_client=http_client,
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
    )
    app.state.rate_limiter = RPMRateLimiter()
    key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000203"),
        name="err-log-key",
        key_prefix="gw_live_err",
        rpm_limit=1,
        tpm_limit=0,
        daily_budget_usd=None,
        cache_namespace="err",
        is_active=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        with TestClient(app) as client:
            # 1st request passes limiter -> upstream 500 -> gateway 502
            r502 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r502.status_code == 502

            # 2nd request exceeds rpm_limit=1 -> gateway 429
            r429 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r429.status_code == 429

        assert len(persisted) == 2
        assert persisted[0].status_code == 502
        assert persisted[0].error_type == "upstream_error"
        assert persisted[0].resolved_model == "mock-small"

        assert persisted[1].status_code == 429
        assert persisted[1].error_type == "rate_limit_exceeded"
        assert persisted[1].resolved_model is None
    finally:
        await http_client.aclose()


def test_request_log_writer_stop_twice_and_restart_no_pending_task_warning() -> None:
    persisted: list[RequestLog] = []
    unraisable_errors: list[BaseException] = []
    loop_errors: list[dict[str, Any]] = []

    class _FakeSession:
        def __init__(self) -> None:
            self._pending: list[RequestLog] = []

        def add_all(self, rows: list[RequestLog]) -> None:
            self._pending.extend(rows)

        async def commit(self) -> None:
            persisted.extend(self._pending)

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    def _entry(tag: str) -> Any:
        return make_log_entry(
            request_id=tag,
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

    writer = RequestLogWriter(
        lambda: _FakeSession(),  # type: ignore[arg-type]
        maxsize=16,
        batch_size=4,
        flush_interval=0.5,
    )

    async def cycle_twice_stop(rows: list[str]) -> None:
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))
        writer.start()
        for tag in rows:
            assert writer.enqueue(_entry(tag)) is True
        await writer.stop()
        # Safe idempotent second stop()
        await writer.stop()

    # Flush any uncollected garbage from earlier tests before enabling strict hooks.
    gc.collect()
    orig_hook = sys.unraisablehook
    try:
        sys.unraisablehook = lambda args: unraisable_errors.append(args.exc_value)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            warnings.filterwarnings("error", message=".*pending.*")
            asyncio.run(cycle_twice_stop(["run1-a", "run1-b"]))
            asyncio.run(cycle_twice_stop(["run2-a"]))
            gc.collect()
    finally:
        sys.unraisablehook = orig_hook

    assert not loop_errors, f"Unexpected asyncio loop errors: {loop_errors}"
    task_errors = [
        e for e in unraisable_errors if not isinstance(e, ResourceWarning)
    ]
    assert not task_errors, f"Unexpected pending task / closed loop errors: {task_errors}"
    expected_ids = [_entry(tag).id for tag in ["run1-a", "run1-b", "run2-a"]]
    assert [row.id for row in persisted] == expected_ids

    # Also verify running FastAPI lifespan twice on the same app leaves zero pending tasks
    reusable_app = create_app(
        settings=Settings(_env_file=None, admin_token="lifespan-twice-admin-token"),
        redis_client=_InMemoryBucketRedis(),  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    unraisable_errors.clear()
    orig_hook = sys.unraisablehook
    try:
        sys.unraisablehook = lambda args: unraisable_errors.append(args.exc_value)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            warnings.filterwarnings("error", message=".*pending.*")
            with TestClient(reusable_app) as c1:
                assert c1.get("/healthz").status_code == 200
            with TestClient(reusable_app) as c2:
                assert c2.get("/healthz").status_code == 200
            gc.collect()
    finally:
        sys.unraisablehook = orig_hook

    task_errors_app = [
        e for e in unraisable_errors if not isinstance(e, ResourceWarning)
    ]
    assert not task_errors_app, f"Unexpected lifespan pending task errors: {task_errors_app}"


async def test_request_log_writer_flushes_all_rows_enqueued_right_before_shutdown() -> None:
    persisted: list[RequestLog] = []

    class _FakeSession:
        def __init__(self) -> None:
            self._pending: list[RequestLog] = []

        def add_all(self, rows: list[RequestLog]) -> None:
            self._pending.extend(rows)

        async def commit(self) -> None:
            persisted.extend(self._pending)

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    writer = RequestLogWriter(
        lambda: _FakeSession(),  # type: ignore[arg-type]
        maxsize=5,
        batch_size=2,
        flush_interval=10.0,
    )
    writer.start()
    # Yield once so worker sits in queue.get(), then fill queue to maxsize and stop immediately
    await asyncio.sleep(0)
    expected_tags = [f"burst-{i}" for i in range(5)]
    for tag in expected_tags:
        assert (
            writer.enqueue(
                make_log_entry(
                    request_id=tag,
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
            )
            is True
        )
    await writer.stop()
    assert len(persisted) == 5
    assert writer.qsize == 0


async def test_db_engine_and_log_writer_timeout_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.db.session as db_session_mod
    from app.db.session import create_db_engine_and_sessionmaker

    defaults = Settings(_env_file=None)
    assert defaults.db_connect_timeout_seconds == 5.0
    assert defaults.db_command_timeout_seconds == 10.0
    assert defaults.log_shutdown_timeout_seconds == 10.0

    captured: dict[str, Any] = {}
    orig_create_async_engine = db_session_mod.create_async_engine

    def spy_create_async_engine(url: str, **kwargs: Any) -> Any:
        captured["url"] = url
        captured["kwargs"] = kwargs
        return orig_create_async_engine(url, **kwargs)

    monkeypatch.setattr(db_session_mod, "create_async_engine", spy_create_async_engine)
    engine, _ = create_db_engine_and_sessionmaker(
        "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway_test",
        connect_timeout_seconds=3.5,
        command_timeout_seconds=7.5,
    )
    try:
        assert captured["kwargs"]["connect_args"] == {
            "timeout": 3.5,
            "command_timeout": 7.5,
        }
    finally:
        await engine.dispose()

    custom_settings = Settings(
        _env_file=None,
        admin_token="timeout-wiring-admin-token",
        log_shutdown_timeout_seconds=4.5,
    )
    app = create_app(
        settings=custom_settings,
        redis_client=_InMemoryBucketRedis(),  # type: ignore[arg-type]
        session_factory=lambda: None,  # type: ignore[arg-type]
    )
    with TestClient(app):
        assert app.state.log_writer._shutdown_timeout_seconds == 4.5


async def test_request_log_writer_stop_times_out_on_hung_session_and_counts_failed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    import app.db.log_writer as log_writer_mod

    error_events: list[tuple[str, dict[str, Any]]] = []
    orig_error = log_writer_mod.logger.error

    def capture_error(event: str, **kw: Any) -> Any:
        error_events.append((event, kw))
        return orig_error(event, **kw)

    monkeypatch.setattr(log_writer_mod.logger, "error", capture_error)

    commit_entered = asyncio.Event()

    class _HungSession:
        def add_all(self, _rows: list[RequestLog]) -> None:
            return None

        async def commit(self) -> None:
            commit_entered.set()
            await asyncio.Future()

        async def __aenter__(self) -> "_HungSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    def _entry(tag: str) -> Any:
        return make_log_entry(
            request_id=tag,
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

    # Case A: Hung during final flush_now() with default failed_log_writes_counter
    failed_log_writes_counter.reset()
    writer_a = RequestLogWriter(
        lambda: _HungSession(),  # type: ignore[arg-type]
        shutdown_timeout_seconds=0.05,
        flush_interval=10.0,
    )
    assert writer_a.enqueue(_entry("hung-a1")) is True
    assert writer_a.enqueue(_entry("hung-a2")) is True
    assert writer_a.enqueue(_entry("hung-a3")) is True

    t0 = time.monotonic()
    await writer_a.stop()
    elapsed_a = time.monotonic() - t0
    assert elapsed_a < 0.5
    assert failed_log_writes_counter.value == 3
    assert writer_a.qsize == 0
    assert any(ev == "request_log_shutdown_flush_timed_out" for ev, _ in error_events)

    # Case B: Hung inside background worker; total stop() stays bounded by 1x timeout
    error_events.clear()
    commit_entered.clear()
    fake_now = 100.0
    counter_b = DroppedLogsCounter()
    writer_b = RequestLogWriter(
        lambda: _HungSession(),  # type: ignore[arg-type]
        batch_size=1,
        flush_interval=10.0,
        shutdown_timeout_seconds=0.05,
        clock=lambda: fake_now,
        failed_writes_counter=counter_b,
    )
    writer_b.start()
    assert writer_b.enqueue(_entry("hung-b1")) is True
    assert writer_b.enqueue(_entry("hung-b2")) is True
    await commit_entered.wait()
    # Advance injected clock past deadline once worker is cancelled so final flush does not wait
    t1 = time.monotonic()

    async def stop_and_advance() -> None:
        nonlocal fake_now
        task = asyncio.create_task(writer_b.stop())
        await asyncio.sleep(0.06)
        fake_now = 100.1
        await task

    await stop_and_advance()
    elapsed_b = time.monotonic() - t1
    assert elapsed_b < 0.5
    # Both in-flight hung-b1 and queued hung-b2 must be counted
    assert counter_b.value == 2
    assert writer_b.qsize == 0
    assert any(ev == "request_log_shutdown_flush_timed_out" for ev, _ in error_events)


async def test_request_log_writer_cancelling_worker_mid_write_loses_no_rows() -> None:
    entered_first = asyncio.Event()
    commit_calls = 0
    persisted: list[RequestLog] = []

    class _FailFirstThenSucceedSession:
        def __init__(self) -> None:
            self._rows: list[RequestLog] = []

        def add_all(self, rows: list[RequestLog]) -> None:
            self._rows.extend(rows)

        async def commit(self) -> None:
            nonlocal commit_calls
            commit_calls += 1
            if commit_calls == 1:
                entered_first.set()
                await asyncio.Future()
            persisted.extend(self._rows)

        async def __aenter__(self) -> "_FailFirstThenSucceedSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    failed_counter = DroppedLogsCounter()
    writer = RequestLogWriter(
        lambda: _FailFirstThenSucceedSession(),  # type: ignore[arg-type]
        batch_size=2,
        flush_interval=10.0,
        failed_writes_counter=failed_counter,
    )
    tags = ["cancel-1", "cancel-2", "cancel-3"]
    expected_ids = []
    for tag in tags:
        entry = make_log_entry(
            request_id=tag,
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
        expected_ids.append(entry.id)
        assert writer.enqueue(entry) is True

    writer.start()
    await entered_first.wait()
    assert writer._in_flight_batch is not None
    assert len(writer._in_flight_batch) == 2

    # Cancel worker mid-write -> batch [cancel-1, cancel-2] returns to front of buffer
    assert writer._task is not None
    writer._task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await writer._task

    assert writer.qsize == 3
    await writer.stop(timeout=1.0)
    assert [row.id for row in persisted] == expected_ids
    assert failed_counter.value == 0
    assert writer.qsize == 0


async def test_request_log_writer_concurrent_worker_and_flush_now_do_not_interleave() -> None:
    active_commits = 0
    max_concurrent = 0
    worker_entered = asyncio.Event()
    release_worker = asyncio.Event()
    persisted: list[RequestLog] = []
    commit_calls = 0

    class _SerializedSession:
        def __init__(self) -> None:
            self._rows: list[RequestLog] = []

        def add_all(self, rows: list[RequestLog]) -> None:
            self._rows.extend(rows)

        async def commit(self) -> None:
            nonlocal active_commits, max_concurrent, commit_calls
            commit_calls += 1
            active_commits += 1
            max_concurrent = max(max_concurrent, active_commits)
            try:
                if commit_calls == 1:
                    worker_entered.set()
                    await release_worker.wait()
                else:
                    await asyncio.sleep(0.01)
                persisted.extend(self._rows)
            finally:
                active_commits -= 1

        async def __aenter__(self) -> "_SerializedSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    def _entry(tag: str) -> Any:
        return make_log_entry(
            request_id=tag,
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

    writer = RequestLogWriter(
        lambda: _SerializedSession(),  # type: ignore[arg-type]
        batch_size=2,
        flush_interval=10.0,
    )
    entries = [_entry(f"conc-{i}") for i in range(3)]
    assert writer.enqueue(entries[0]) is True
    assert writer.enqueue(entries[1]) is True
    writer.start()
    await worker_entered.wait()

    # Enqueue 3rd row while worker holds lock, then call flush_now(): it must wait
    assert writer.enqueue(entries[2]) is True
    flush_task = asyncio.create_task(writer.flush_now())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert flush_task.done() is False

    release_worker.set()
    await flush_task
    assert len(persisted) == 3

    # Also test two concurrent flush_now() calls directly
    more_entries = [_entry(f"conc-{i}") for i in range(3, 7)]
    for e in more_entries:
        assert writer.enqueue(e) is True
    await asyncio.gather(writer.flush_now(), writer.flush_now())

    await writer.stop()
    assert max_concurrent == 1
    assert [r.id for r in persisted] == [e.id for e in entries + more_entries]
    assert writer.qsize == 0


