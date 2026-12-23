"""Contract tests verifying compatibility with the official OpenAI Python SDK."""

import asyncio
import uuid
from typing import Any

import httpx
import openai
import pytest
from fastapi import FastAPI
from sqlalchemy import select

from app.core.auth import AuthenticatedKey, auth_cache_key, hash_api_key
from app.core.config import Settings
from app.db.models import APIKey
from app.main import create_app
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


class _InMemoryRedis:
    """Minimal async Redis double for contract test bearer auth caching."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self._store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        del ex
        self._store[key] = value
        return True

    async def delete(self, *keys: str) -> int:
        deleted = 0
        for key in keys:
            if key in self._store:
                del self._store[key]
                deleted += 1
        return deleted

    async def eval(
        self, _script: str, numkeys: int, *_args: object
    ) -> list[int] | str | int | None:
        if "ZREM" in _script:
            return None
        if "ZPOPMIN" in _script:
            return 1
        if int(numkeys) == 2:
            rpm_cap = int(_args[2])  # type: ignore[arg-type]
            tpm_cap = int(_args[4])  # type: ignore[arg-type]
            return [
                1,
                max(0, rpm_cap - 1),
                0,
                9_999_999_999,
                max(0, tpm_cap - 10),
                0,
                9_999_999_999,
                0,
            ]
        return [max(0, int(_args[1]) - 1), 9_999_999_999]  # type: ignore[arg-type]

    async def aclose(self) -> None:
        return None


class _ScalarResult:
    def __init__(self, row: APIKey | None) -> None:
        self._row = row

    def scalar_one_or_none(self) -> APIKey | None:
        return self._row


class _InMemorySession:
    def __init__(self, rows_by_hash: dict[str, APIKey]) -> None:
        self._rows_by_hash = rows_by_hash

    async def execute(self, stmt: Any) -> _ScalarResult:
        compiled = stmt.compile()
        key_hash = next(iter(compiled.params.values()), None)
        return _ScalarResult(self._rows_by_hash.get(key_hash))

    def add_all(self, _objs: list[Any]) -> None:
        return None

    async def commit(self) -> None:
        return None

    async def __aenter__(self) -> "_InMemorySession":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None


def _build_session_factory(rows_by_hash: dict[str, APIKey]) -> Any:
    def _factory() -> _InMemorySession:
        # Touch select(APIKey) compatibility if needed; session maps compiled param by hash.
        _ = select(APIKey)
        return _InMemorySession(rows_by_hash)

    return _factory


ACTIVE_RAW_KEY = "gw_live_contract_active_key_1234567890"
DISABLED_RAW_KEY = "gw_live_contract_disabled_key_1234567890"


def _make_contract_gateway(
    mock_settings: MockSettings | None = None,
    gateway_settings: Settings | None = None,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[FastAPI, httpx.AsyncClient, _InMemoryRedis]:
    """Build a gateway FastAPI app wired to an in-process mock LLM and test keys."""
    if upstream_transport is None:
        mock_app = create_mock_app(mock_settings or MockSettings(output_tokens=6))
        upstream_transport = httpx.ASGITransport(app=mock_app)

    upstream_client = httpx.AsyncClient(transport=upstream_transport)
    redis_double = _InMemoryRedis()

    active_row = APIKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000010"),
        name="contract-active",
        key_hash=hash_api_key(ACTIVE_RAW_KEY),
        key_prefix=ACTIVE_RAW_KEY[:16],
        rpm_limit=100,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="contract-active",
        is_active=True,
    )
    disabled_row = APIKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000011"),
        name="contract-disabled",
        key_hash=hash_api_key(DISABLED_RAW_KEY),
        key_prefix=DISABLED_RAW_KEY[:16],
        rpm_limit=100,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="contract-disabled",
        is_active=False,
    )

    rows_by_hash = {
        active_row.key_hash: active_row,
        disabled_row.key_hash: disabled_row,
    }
    # Pre-seed Redis for deterministic auth behaviour while also supporting DB fallback.
    redis_double._store[auth_cache_key(active_row.key_hash)] = (
        AuthenticatedKey.from_orm(active_row).to_cache_json()
    )

    app = create_app(
        settings=gateway_settings or Settings(_env_file=None),
        http_client=upstream_client,
        session_factory=_build_session_factory(rows_by_hash),
        redis_client=redis_double,  # type: ignore[arg-type]
    )
    return app, upstream_client, redis_double


def _make_sdk_client(
    gateway_app: FastAPI,
    api_key: str = ACTIVE_RAW_KEY,
) -> tuple[openai.AsyncOpenAI, httpx.AsyncClient]:
    """Create an official AsyncOpenAI client pointing at the ASGI gateway app."""
    sdk_http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway_app))
    client = openai.AsyncOpenAI(
        api_key=api_key,
        base_url="http://gateway.test/v1",
        http_client=sdk_http_client,
        max_retries=0,
    )
    return client, sdk_http_client


async def test_sdk_models_list_returns_configured_aliases() -> None:
    app, upstream_client, _ = _make_contract_gateway()
    client, sdk_http_client = _make_sdk_client(app)
    try:
        models_page = await client.models.list()
        model_ids = [m.id for m in models_page.data]
        assert model_ids == ["fast", "strong", "auto"]
        assert all(m.object == "model" for m in models_page.data)
        assert all(m.owned_by == "llm-gateway" for m in models_page.data)
    finally:
        await sdk_http_client.aclose()
        await upstream_client.aclose()


async def test_sdk_non_streaming_chat_completion_and_extra_fields() -> None:
    app, upstream_client, _ = _make_contract_gateway(MockSettings(output_tokens=12))
    client, sdk_http_client = _make_sdk_client(app)
    try:
        raw_resp = await client.chat.completions.with_raw_response.create(
            model="fast",
            messages=[
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Say hello to the contract suite"},
            ],
            temperature=0.1,
            max_tokens=5,
            extra_body={"seed": 42, "custom_vendor_flag": {"mode": "strict"}},
        )
        assert raw_resp.status_code == 200
        assert raw_resp.headers.get("x-request-id")
        assert raw_resp.headers.get("x-gw-provider") == "mock"
        assert raw_resp.headers.get("x-gw-model") == "mock-small"

        completion = raw_resp.parse()
        assert completion.object == "chat.completion"
        assert completion.model == "mock-small"
        assert completion.id.startswith("chatcmpl-")
        assert len(completion.choices) == 1
        choice = completion.choices[0]
        assert choice.message.role == "assistant"
        assert choice.message.content is not None
        assert len(choice.message.content.split()) == 5
        assert choice.finish_reason == "length"
        assert completion.usage is not None
        assert completion.usage.prompt_tokens > 0
        assert completion.usage.completion_tokens == 5
        assert (
            completion.usage.total_tokens
            == completion.usage.prompt_tokens + completion.usage.completion_tokens
        )
    finally:
        await sdk_http_client.aclose()
        await upstream_client.aclose()


async def test_sdk_streaming_chat_completion_and_usage() -> None:
    app, upstream_client, _ = _make_contract_gateway(MockSettings(output_tokens=7))
    client, sdk_http_client = _make_sdk_client(app)
    try:
        stream = await client.chat.completions.create(
            model="fast",
            messages=[{"role": "user", "content": "Stream seven words please"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks = [chunk async for chunk in stream]
        assert len(chunks) >= 3
        assert all(c.object == "chat.completion.chunk" for c in chunks)
        assert all(c.model == "mock-small" for c in chunks)

        text_parts: list[str] = []
        finish_reasons: list[str] = []
        usage_chunks = []
        for chunk in chunks:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta.content:
                    text_parts.append(delta.content)
                if chunk.choices[0].finish_reason is not None:
                    finish_reasons.append(chunk.choices[0].finish_reason)
            if chunk.usage is not None:
                usage_chunks.append(chunk.usage)

        assembled = "".join(text_parts)
        assert len(assembled.split()) == 7
        assert finish_reasons == ["stop"]
        assert len(usage_chunks) == 1
        assert usage_chunks[0].prompt_tokens == 4
        assert usage_chunks[0].completion_tokens == 7
        assert usage_chunks[0].total_tokens == 11
    finally:
        await sdk_http_client.aclose()
        await upstream_client.aclose()


async def test_sdk_error_cases_map_to_openai_exceptions() -> None:
    app, upstream_client, _ = _make_contract_gateway(
        gateway_settings=Settings(_env_file=None, max_request_body_bytes=512)
    )

    invalid_client, invalid_http = _make_sdk_client(app, api_key="gw_live_not_a_real_key")
    disabled_client, disabled_http = _make_sdk_client(app, api_key=DISABLED_RAW_KEY)
    valid_client, valid_http = _make_sdk_client(app, api_key=ACTIVE_RAW_KEY)

    try:
        # 401: invalid API key
        with pytest.raises(openai.AuthenticationError) as auth_exc:
            await invalid_client.chat.completions.create(
                model="fast",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert auth_exc.value.status_code == 401
        assert auth_exc.value.code == "invalid_api_key"

        # 403: disabled API key
        with pytest.raises(openai.PermissionDeniedError) as perm_exc:
            await disabled_client.models.list()
        assert perm_exc.value.status_code == 403
        assert perm_exc.value.code == "key_disabled"

        # 400: unknown model alias
        with pytest.raises(openai.BadRequestError) as model_exc:
            await valid_client.chat.completions.create(
                model="does-not-exist",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert model_exc.value.status_code == 400
        assert model_exc.value.code == "model_not_found"

        # 400: invalid parameter / validation error
        with pytest.raises(openai.BadRequestError) as val_exc:
            await valid_client.chat.completions.create(
                model="fast",
                messages=[{"role": "user", "content": "hi"}],
                temperature=9.9,
            )
        assert val_exc.value.status_code == 400

        # 413: request body exceeds configured limit
        with pytest.raises(openai.APIStatusError) as large_exc:
            await valid_client.chat.completions.create(
                model="fast",
                messages=[{"role": "user", "content": "x" * 600}],
            )
        assert large_exc.value.status_code == 413
        assert large_exc.value.code == "request_too_large"
    finally:
        await invalid_http.aclose()
        await disabled_http.aclose()
        await valid_http.aclose()
        await upstream_client.aclose()


async def test_sdk_upstream_502_and_504_errors() -> None:
    # 502: upstream 5xx failure
    failing_app, failing_upstream, _ = _make_contract_gateway(
        MockSettings(error_rate=1.0, error_status_code=500)
    )
    failing_client, failing_http = _make_sdk_client(failing_app)

    # 504: total request deadline exceeded on slow upstream timeout
    async def timeout_handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.08)
        raise httpx.ReadTimeout("upstream timed out")

    timeout_app, timeout_upstream, _ = _make_contract_gateway(
        gateway_settings=Settings(
            _env_file=None,
            upstream_total_timeout_seconds=0.04,
            upstream_candidate_timeout_seconds=0.04,
            upstream_max_retries=0,
        ),
        upstream_transport=httpx.MockTransport(timeout_handler),
    )
    timeout_client, timeout_http = _make_sdk_client(timeout_app)

    try:
        with pytest.raises(openai.APIStatusError) as err_502:
            await failing_client.chat.completions.create(
                model="fast",
                messages=[{"role": "user", "content": "trigger 502"}],
            )
        assert err_502.value.status_code == 502
        assert err_502.value.code == "upstream_error"

        with pytest.raises(openai.APIStatusError) as err_504:
            await timeout_client.chat.completions.create(
                model="fast",
                messages=[{"role": "user", "content": "trigger 504"}],
            )
        assert err_504.value.status_code == 504
        assert err_504.value.code == "gateway_timeout"
    finally:
        await failing_http.aclose()
        await failing_upstream.aclose()
        await timeout_http.aclose()
        await timeout_upstream.aclose()
