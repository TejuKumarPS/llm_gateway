"""Unit tests for provider adapters, GET /v1/models, and non-streaming proxy."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import AliasConfig, CandidateConfig, ModelsConfig, Settings
from app.db.log_writer import RequestLogWriter
from app.main import create_app
from app.providers import OpenAICompatProvider, ProviderError
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


def _with_test_auth(app: FastAPI) -> FastAPI:
    key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
        name="test-key",
        key_prefix="gw_live_test",
        rpm_limit=0,  # Unlimited in proxy unit tests to avoid Redis dependency
        tpm_limit=0,
        daily_budget_usd=None,
        cache_namespace="test",
        is_active=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key
    return app


def _make_gateway_with_mock_asgi(
    mock_settings: MockSettings | None = None,
    gateway_settings: Settings | None = None,
) -> tuple[TestClient, httpx.AsyncClient]:
    mock_app = create_mock_app(mock_settings or MockSettings(output_tokens=8))
    transport = httpx.ASGITransport(app=mock_app)
    shared_client = httpx.AsyncClient(transport=transport)
    app = _with_test_auth(
        create_app(
            settings=gateway_settings or Settings(_env_file=None),
            http_client=shared_client,
            log_writer=RequestLogWriter(None),
        )
    )
    return TestClient(app), shared_client


def test_list_models_returns_openai_format() -> None:
    app = _with_test_auth(
        create_app(Settings(_env_file=None), log_writer=RequestLogWriter(None))
    )
    with TestClient(app) as client:
        resp = client.get("/v1/models")

    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    ids = [item["id"] for item in body["data"]]
    assert ids == ["fast", "strong", "auto"]
    assert all(item["object"] == "model" for item in body["data"])
    assert all(item["owned_by"] == "llm-gateway" for item in body["data"])


def test_shared_http_client_lifespan() -> None:
    app = create_app(Settings(_env_file=None), log_writer=RequestLogWriter(None))
    with TestClient(app):
        client_ref = app.state.http_client
        assert isinstance(client_ref, httpx.AsyncClient)
        assert not client_ref.is_closed
    assert client_ref.is_closed


async def test_proxy_chat_completion_against_mock_llm() -> None:
    test_client, shared_client = _make_gateway_with_mock_asgi()
    try:
        with test_client as client:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hello proxy"}],
                    "temperature": 0.2,
                },
            )
        assert resp.status_code == 200
        assert resp.headers.get("X-GW-Provider") == "mock"
        assert resp.headers.get("X-GW-Model") == "mock-small"
        assert resp.headers.get("X-Request-Id")

        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["model"] == "mock-small"
        assert body["usage"]["prompt_tokens"] == 2
        assert body["usage"]["completion_tokens"] == 8
    finally:
        await shared_client.aclose()


async def test_unknown_request_fields_and_provider_auth_pass_through() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )

    shared_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    models = ModelsConfig(
        aliases={
            "smart": AliasConfig(
                candidates=[CandidateConfig(provider="openai", model="gpt-4o-mini")]
            )
        }
    )
    settings = Settings(
        _env_file=None,
        provider_openai_api_key="sk-test-openai-secret",
        provider_openai_base_url="https://api.openai.com/v1",
    )
    app = _with_test_auth(
        create_app(
            settings=settings,
            models_config=models,
            http_client=shared_client,
            log_writer=RequestLogWriter(None),
        )
    )

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "smart",
                    "messages": [{"role": "user", "content": "hi", "name": "alice"}],
                    "seed": 42,
                    "top_p": 0.9,
                    "tools": [{"type": "function", "function": {"name": "ping"}}],
                    "custom_vendor_flag": {"mode": "strict"},
                },
            )
        assert resp.status_code == 200
        assert resp.headers.get("X-GW-Provider") == "openai"
        assert resp.headers.get("X-GW-Model") == "gpt-4o-mini"
        assert captured["url"] == "https://api.openai.com/v1/chat/completions"
        assert captured["auth"] == "Bearer sk-test-openai-secret"
        assert captured["body"]["model"] == "gpt-4o-mini"
        assert captured["body"]["seed"] == 42
        assert captured["body"]["top_p"] == 0.9
        assert captured["body"]["tools"] == [
            {"type": "function", "function": {"name": "ping"}}
        ]
        assert captured["body"]["custom_vendor_flag"] == {"mode": "strict"}
        assert captured["body"]["messages"][0]["name"] == "alice"
    finally:
        await shared_client.aclose()


async def test_proxy_error_cases() -> None:
    # 1. Unknown model, malformed JSON, validation error, stream=true, body > limit
    small_limit_settings = Settings(_env_file=None, max_request_body_bytes=200)
    test_client, shared_client = _make_gateway_with_mock_asgi(
        gateway_settings=small_limit_settings
    )
    try:
        with test_client as client:
            unknown = client.post(
                "/v1/chat/completions",
                json={"model": "missing", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert unknown.status_code == 400
            assert unknown.json()["error"]["code"] == "model_not_found"

            bad_json = client.post(
                "/v1/chat/completions",
                content=b"{not-json",
                headers={"Content-Type": "application/json"},
            )
            assert bad_json.status_code == 400
            assert bad_json.json()["error"]["code"] == "invalid_json"

            empty_msgs = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": []},
            )
            assert empty_msgs.status_code == 400
            assert empty_msgs.json()["error"]["type"] == "invalid_request_error"

            too_large = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "x" * 250}],
                },
            )
            assert too_large.status_code == 413
            assert too_large.json()["error"]["code"] == "request_too_large"
    finally:
        await shared_client.aclose()

    # 2. Upstream 500 -> 502
    err_client, err_shared = _make_gateway_with_mock_asgi(MockSettings(error_rate=1.0))
    try:
        with err_client as client:
            resp = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert resp.status_code == 502
        assert resp.json()["error"]["type"] == "upstream_error"
    finally:
        await err_shared.aclose()

    # 3. Total deadline exceeded on slow upstream timeout -> 504
    async def timeout_handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.08)
        raise httpx.ReadTimeout("timed out")

    timeout_shared = httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    timeout_app = _with_test_auth(
        create_app(
            Settings(
                _env_file=None,
                upstream_total_timeout_seconds=0.04,
                upstream_candidate_timeout_seconds=0.04,
                upstream_max_retries=0,
            ),
            http_client=timeout_shared,
            log_writer=RequestLogWriter(None),
        )
    )
    try:
        with TestClient(timeout_app) as client:
            resp = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert resp.status_code == 504
        assert resp.json()["error"]["type"] == "timeout_error"
    finally:
        await timeout_shared.aclose()


async def test_chunked_body_limit_stops_early_and_exact_limit_succeeds() -> None:
    valid_payload = json.dumps(
        {"model": "fast", "messages": [{"role": "user", "content": "ok"}]}
    ).encode("utf-8")
    exact_limit = len(valid_payload)

    mock_app = create_mock_app(MockSettings(output_tokens=4))
    upstream_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    gateway_app = _with_test_auth(
        create_app(
            settings=Settings(_env_file=None, max_request_body_bytes=exact_limit),
            http_client=upstream_client,
            log_writer=RequestLogWriter(None),
        )
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway_app),
            base_url="http://gateway.test",
        ) as client:
            # 1. Chunked body with no Content-Length at exact limit -> 200
            async def exact_stream() -> AsyncIterator[bytes]:
                mid = len(valid_payload) // 2
                yield valid_payload[:mid]
                yield valid_payload[mid:]

            exact_resp = await client.post(
                "/v1/chat/completions",
                content=exact_stream(),
                headers={"Content-Type": "application/json"},
            )
            assert exact_resp.status_code == 200

            # 2. Oversized chunked body with no Content-Length -> 413 without reading all chunks
            chunks_yielded = 0

            async def oversized_stream() -> AsyncIterator[bytes]:
                nonlocal chunks_yielded
                for _ in range(5):
                    chunks_yielded += 1
                    yield b"x" * 50

            over_resp = await client.post(
                "/v1/chat/completions",
                content=oversized_stream(),
                headers={"Content-Type": "application/json"},
            )
            assert over_resp.status_code == 413
            assert over_resp.json()["error"]["code"] == "request_too_large"
            assert chunks_yielded < 5
    finally:
        await upstream_client.aclose()


@pytest.mark.parametrize(
    (
        "upstream_status",
        "upstream_message",
        "expected_status",
        "expected_type",
        "expected_retryable",
        "echo_upstream_message",
    ),
    [
        (400, "Invalid temperature value", 400, "invalid_request_error", False, True),
        (404, "Model not found upstream", 502, "upstream_error", False, True),
        (413, "Prompt exceeds upstream limit", 400, "invalid_request_error", False, True),
        (422, "Unprocessable upstream payload", 400, "invalid_request_error", False, True),
        (401, "Incorrect API key provided: sk-secret-123", 502, "upstream_error", False, False),
        (403, "Forbidden for key sk-secret-123", 502, "upstream_error", False, False),
        (429, "Upstream rate limit reached", 502, "upstream_error", True, True),
        (500, "Upstream internal error", 502, "upstream_error", True, True),
        (503, "Upstream overloaded", 502, "upstream_error", True, True),
    ],
)
async def test_upstream_error_mapping(
    upstream_status: int,
    upstream_message: str,
    expected_status: int,
    expected_type: str,
    expected_retryable: bool,
    echo_upstream_message: bool,
) -> None:
    def error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            upstream_status,
            json={"error": {"message": upstream_message, "type": "err"}},
        )

    shared_client = httpx.AsyncClient(transport=httpx.MockTransport(error_handler))
    app = _with_test_auth(
        create_app(
            Settings(_env_file=None),
            http_client=shared_client,
            log_writer=RequestLogWriter(None),
        )
    )

    try:
        # Verify ProviderError preserves retryable flag
        provider = OpenAICompatProvider("mock", "http://mock/v1", shared_client)
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat_completion({"model": "mock-small", "messages": []})
        assert exc_info.value.retryable is expected_retryable

        with TestClient(app) as client:
            resp = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert resp.status_code == expected_status
        err = resp.json()["error"]
        assert err["type"] == expected_type
        if echo_upstream_message:
            assert err["message"] == upstream_message
        else:
            assert err["message"] == "Upstream provider rejected the gateway credentials"
            assert "sk-secret-123" not in err["message"]
    finally:
        await shared_client.aclose()
