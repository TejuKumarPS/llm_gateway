"""Chat completions proxy endpoint (`POST /v1/chat/completions`)."""

import json
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import CandidateConfig, ModelsConfig, Settings
from app.core.errors import (
    BadRequestError,
    GatewayError,
    GatewayTimeoutError,
    PayloadTooLargeError,
    RateLimitError,
    UpstreamError,
)
from app.pipeline.ratelimit import RPMRateLimiter
from app.pipeline.streaming import stream_upstream_sse
from app.providers import ProviderError, build_provider

router = APIRouter(tags=["chat"])


class ChatMessage(BaseModel):
    """Single chat message; unknown fields (e.g. name, tool_calls) pass through."""

    model_config = ConfigDict(extra="allow")

    role: str = Field(min_length=1)
    content: Any = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request; unknown fields pass through unchanged."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False


def _resolve_candidate(alias_name: str, models_config: ModelsConfig) -> CandidateConfig:
    """Resolve a requested model alias to its primary upstream candidate."""
    alias = models_config.get_alias(alias_name)
    if alias is None:
        raise BadRequestError(
            f"Unknown model alias '{alias_name}'",
            code="model_not_found",
            param="model",
        )

    if alias.candidates:
        return alias.candidates[0]

    # Simple default for routed aliases (e.g. `auto`) until rule-based routing lands in S21.
    target_alias_name = alias.tiers.get("cheap") or next(iter(alias.tiers.values()))
    target_alias = models_config.get_alias(target_alias_name)
    if target_alias is None or not target_alias.candidates:
        raise BadRequestError(
            f"Alias '{alias_name}' tier '{target_alias_name}' has no candidates",
            code="invalid_model_config",
            param="model",
        )
    return target_alias.candidates[0]


async def _parse_chat_request(
    request: Request, max_body_bytes: int
) -> ChatCompletionRequest:
    """Enforce body size limit incrementally and validate JSON against `ChatCompletionRequest`."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_body_bytes:
                raise PayloadTooLargeError()
        except ValueError:
            pass

    chunks: list[bytes] = []
    total_bytes = 0
    async for chunk in request.stream():
        if not chunk:
            continue
        total_bytes += len(chunk)
        if total_bytes > max_body_bytes:
            raise PayloadTooLargeError()
        chunks.append(chunk)

    raw_body = b"".join(chunks)

    try:
        raw_json = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise BadRequestError("Malformed JSON request body", code="invalid_json") from exc

    if not isinstance(raw_json, dict):
        raise BadRequestError("Request body must be a JSON object", code="invalid_request")

    try:
        return ChatCompletionRequest.model_validate(raw_json)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def _map_provider_error(exc: ProviderError) -> GatewayError:
    """Translate a `ProviderError` into the client-facing `GatewayError`."""
    if exc.status_code == 504:
        return GatewayTimeoutError(exc.message)
    if exc.status_code in {400, 404, 413, 422}:
        return BadRequestError(exc.message)
    if exc.status_code in {401, 403}:
        return UpstreamError(
            "Upstream provider rejected the gateway credentials",
            code="upstream_auth_error",
        )
    return UpstreamError(exc.message)


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    api_key: Annotated[AuthenticatedKey, Depends(require_api_key)],
) -> Response:
    """Proxy a streaming or non-streaming chat completion request to the resolved provider."""
    settings: Settings = request.app.state.settings
    models_config: ModelsConfig = request.app.state.models_config
    http_client: httpx.AsyncClient = request.app.state.http_client
    redis_client: Redis | None = getattr(request.app.state, "redis_client", None)
    rate_limiter: RPMRateLimiter = getattr(request.app.state, "rate_limiter", None) or (
        RPMRateLimiter()
    )

    payload = await _parse_chat_request(request, settings.max_request_body_bytes)
    rl_result = await rate_limiter.check_rpm(redis_client, api_key)
    if not rl_result.allowed:
        raise RateLimitError(headers=rl_result.headers(include_retry_after=True))

    candidate = _resolve_candidate(payload.model, models_config)
    provider = build_provider(
        candidate.provider,
        settings,
        http_client,
        base_url_override=candidate.base_url,
    )

    upstream_payload = payload.model_dump(exclude_unset=True)
    upstream_payload["model"] = candidate.model
    gateway_headers = {
        "X-GW-Provider": candidate.provider,
        "X-GW-Model": candidate.model,
        **rl_result.headers(),
    }

    if payload.stream:
        try:
            upstream_stream = await provider.stream_chat_completion(upstream_payload)
        except ProviderError as exc:
            raise _map_provider_error(exc) from exc

        raw_messages = [msg.model_dump() for msg in payload.messages]
        return StreamingResponse(
            stream_upstream_sse(
                request=request,
                upstream=upstream_stream,
                messages_payload=raw_messages,
                provider_name=candidate.provider,
                model_name=candidate.model,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", **gateway_headers},
        )

    try:
        result = await provider.chat_completion(upstream_payload)
    except ProviderError as exc:
        raise _map_provider_error(exc) from exc

    return JSONResponse(status_code=200, content=result, headers=gateway_headers)
