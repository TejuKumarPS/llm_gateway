"""Chat completions proxy endpoint (`POST /v1/chat/completions`)."""

import asyncio
import json
import random
import time
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Annotated, Any

import anyio
import httpx
import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import CandidateConfig, ModelsConfig, PricingConfig, Settings
from app.core.errors import (
    BadRequestError,
    GatewayError,
    GatewayTimeoutError,
    PayloadTooLargeError,
    RateLimitError,
    UpstreamError,
)
from app.core.tokens import count_text_tokens, estimate_messages_tokens
from app.db.log_writer import RequestLogWriter, make_log_entry
from app.metrics import GatewayMetrics, sanitize_model_label, sanitize_provider_label
from app.pipeline.cache import (
    ExactCache,
    build_exact_cache_hash,
    build_params_hash,
    evaluate_request_eligibility,
    replay_cached_sse,
)
from app.pipeline.ratelimit import RPMRateLimiter
from app.pipeline.retry import (
    ClientDisconnectedError,
    ProviderRetryBudget,
    RetryConfig,
    RetryExecutionError,
    execute_with_retry,
)
from app.pipeline.semantic_cache import (
    SemanticCache,
    build_semantic_context_hash,
    extract_last_user_message,
)
from app.pipeline.streaming import (
    OpenedUpstreamStream,
    StreamOutcome,
    open_stream_with_first_chunk,
    stream_upstream_sse,
)
from app.providers import ProviderError, build_provider

logger = structlog.get_logger(__name__)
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


def _resolve_candidate(
    alias_name: str, models_config: ModelsConfig
) -> tuple[CandidateConfig, str]:
    """Resolve a requested model alias to `(primary_candidate, route_reason)`."""
    alias = models_config.get_alias(alias_name)
    if alias is None:
        raise BadRequestError(
            f"Unknown model alias '{alias_name}'",
            code="model_not_found",
            param="model",
        )

    if alias.candidates:
        return alias.candidates[0], "direct"

    # Simple default for routed aliases (e.g. `auto`) until rule-based routing lands in S21.
    target_alias_name = alias.tiers.get("cheap") or next(iter(alias.tiers.values()))
    target_alias = models_config.get_alias(target_alias_name)
    if target_alias is None or not target_alias.candidates:
        raise BadRequestError(
            f"Alias '{alias_name}' tier '{target_alias_name}' has no candidates",
            code="invalid_model_config",
            param="model",
        )
    return target_alias.candidates[0], f"{alias_name}:default_{target_alias_name}"


async def _parse_chat_request(
    request: Request, max_body_bytes: int
) -> tuple[ChatCompletionRequest, dict[str, Any]]:
    """Enforce body size limit incrementally and return `(validated_model, raw_json)`."""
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
        return ChatCompletionRequest.model_validate(raw_json), raw_json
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


def _extract_completion_usage(
    result: dict[str, Any],
    raw_messages: list[dict[str, Any]],
) -> tuple[int, int, bool]:
    """Return `(prompt_tokens, completion_tokens, tokens_estimated)` for non-streaming JSON."""
    usage = result.get("usage")
    if isinstance(usage, dict) and (
        "prompt_tokens" in usage or "completion_tokens" in usage
    ):
        prompt_tokens = max(0, int(usage.get("prompt_tokens") or 0))
        completion_tokens = max(0, int(usage.get("completion_tokens") or 0))
        return prompt_tokens, completion_tokens, False

    prompt_est = estimate_messages_tokens(raw_messages)
    completion_text = ""
    choices = result.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                completion_text = msg["content"]
    return prompt_est, count_text_tokens(completion_text), True


def _enqueue_request_log(
    log_writer: RequestLogWriter | None,
    *,
    request: Request,
    api_key: AuthenticatedKey,
    requested_model: str,
    resolved_provider: str | None,
    resolved_model: str | None,
    route_reason: str | None,
    cache_status: str,
    status_code: int,
    stream: bool,
    prompt_tokens: int,
    completion_tokens: int,
    tokens_estimated: bool,
    cost_usd: Decimal,
    latency_ms: float,
    ttfb_ms: float | None = None,
    similarity_score: float | None = None,
    retries: int = 0,
    error_type: str | None = None,
) -> None:
    if log_writer is None:
        return
    request_id: str | None = getattr(request.state, "request_id", None)
    log_writer.enqueue(
        make_log_entry(
            request_id=request_id,
            api_key_id=api_key.id,
            requested_model=requested_model,
            resolved_provider=resolved_provider,
            resolved_model=resolved_model,
            route_reason=route_reason,
            cache_status=cache_status,
            status_code=status_code,
            stream=stream,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tokens_estimated=tokens_estimated,
            cost_usd=cost_usd,
            latency_ms=round(latency_ms, 3),
            ttfb_ms=ttfb_ms,
            similarity_score=similarity_score,
            retries=retries,
            error_type=error_type,
        )
    )


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    api_key: Annotated[AuthenticatedKey, Depends(require_api_key)],
) -> Response:
    """Proxy a streaming or non-streaming chat completion request to the resolved provider."""
    req_start = time.perf_counter()
    settings: Settings = request.app.state.settings
    models_config: ModelsConfig = request.app.state.models_config
    pricing_config: PricingConfig = getattr(
        request.app.state, "pricing_config", None
    ) or PricingConfig()
    http_client: httpx.AsyncClient = request.app.state.http_client
    redis_client: Redis | None = getattr(request.app.state, "redis_client", None)
    rate_limiter: RPMRateLimiter = getattr(request.app.state, "rate_limiter", None) or (
        RPMRateLimiter()
    )
    exact_cache: ExactCache | None = getattr(request.app.state, "exact_cache", None)
    semantic_cache: SemanticCache | None = getattr(request.app.state, "semantic_cache", None)
    log_writer: RequestLogWriter | None = getattr(request.app.state, "log_writer", None)
    metrics: GatewayMetrics | None = getattr(request.app.state, "metrics", None)

    try:
        payload, raw_request_payload = await _parse_chat_request(
            request, settings.max_request_body_bytes
        )
    except PayloadTooLargeError:
        if metrics is not None:
            metrics.record_request(
                status=413,
                cache="BYPASS",
                provider="none",
                model="unknown",
                duration_seconds=time.perf_counter() - req_start,
                overhead_seconds=time.perf_counter() - req_start,
            )
        raise
    except (GatewayError, RequestValidationError) as exc:
        if metrics is not None:
            status = exc.status_code if isinstance(exc, GatewayError) else 400
            metrics.record_request(
                status=status,
                cache="BYPASS",
                provider="none",
                model="unknown",
                duration_seconds=time.perf_counter() - req_start,
                overhead_seconds=time.perf_counter() - req_start,
            )
        raise

    safe_model = sanitize_model_label(payload.model, models_config)
    raw_messages = [msg.model_dump() for msg in payload.messages]
    prompt_estimate = estimate_messages_tokens(raw_messages)
    max_tokens_reserve = (
        payload.max_tokens if payload.max_tokens is not None else settings.default_max_tokens
    )
    reserved_tokens = prompt_estimate + max_tokens_reserve

    rl_result = await rate_limiter.check_admission(
        redis_client,
        api_key,
        reserved_tokens=reserved_tokens,
    )
    if not rl_result.allowed:
        err = RateLimitError(
            headers={**rl_result.headers(include_retry_after=True), "X-GW-Cache": "BYPASS"}
        )
        elapsed_s = time.perf_counter() - req_start
        if metrics is not None:
            metrics.record_rate_limited(reason=rl_result.rejected_by or "unknown")
            metrics.record_request(
                status=err.status_code,
                cache="BYPASS",
                provider="none",
                model=safe_model,
                duration_seconds=elapsed_s,
                overhead_seconds=elapsed_s,
            )
        _enqueue_request_log(
            log_writer,
            request=request,
            api_key=api_key,
            requested_model=payload.model,
            resolved_provider=None,
            resolved_model=None,
            route_reason=None,
            cache_status="BYPASS",
            status_code=err.status_code,
            stream=payload.stream,
            prompt_tokens=0,
            completion_tokens=0,
            tokens_estimated=False,
            cost_usd=Decimal("0"),
            latency_ms=elapsed_s * 1000.0,
            error_type=err.code,
        )
        raise err

    tpm_refunded = False

    async def _refund_reserved(actual_tokens: int) -> tuple[int, int] | None:
        nonlocal tpm_refunded
        if tpm_refunded or rl_result.tpm_reserved <= 0:
            return None
        tpm_refunded = True
        with anyio.CancelScope(shield=True):
            return await rate_limiter.refund_tpm(
                redis_client,
                api_key,
                reserved_tokens=rl_result.tpm_reserved,
                actual_tokens=actual_tokens,
            )

    try:
        candidate, route_reason = _resolve_candidate(payload.model, models_config)
        provider = build_provider(
            candidate.provider,
            settings,
            http_client,
            base_url_override=candidate.base_url,
        )
    except GatewayError as exc:
        await _refund_reserved(0)
        elapsed_s = time.perf_counter() - req_start
        if metrics is not None:
            metrics.record_request(
                status=exc.status_code,
                cache="BYPASS",
                provider="none",
                model=safe_model,
                duration_seconds=elapsed_s,
                overhead_seconds=elapsed_s,
            )
        _enqueue_request_log(
            log_writer,
            request=request,
            api_key=api_key,
            requested_model=payload.model,
            resolved_provider=None,
            resolved_model=None,
            route_reason=None,
            cache_status="BYPASS",
            status_code=exc.status_code,
            stream=payload.stream,
            prompt_tokens=0,
            completion_tokens=0,
            tokens_estimated=False,
            cost_usd=Decimal("0"),
            latency_ms=elapsed_s * 1000.0,
            error_type=exc.code or exc.error_type,
        )
        raise
    except Exception:
        await _refund_reserved(0)
        raise

    safe_provider = sanitize_provider_label(candidate.provider, models_config)
    client_stream_options = raw_request_payload.get("stream_options")
    client_requested_usage = isinstance(client_stream_options, dict) and bool(
        client_stream_options.get("include_usage", False)
    )

    eligibility = evaluate_request_eligibility(
        temperature=payload.temperature,
        raw_payload=raw_request_payload,
        cache_header=request.headers.get("x-gw-cache"),
        max_temperature=settings.cache_max_temperature,
    )
    cache_hash: str | None = None
    sem_context_hash: str | None = None
    sem_params_hash: str | None = None
    last_user_text: str | None = None
    sem_query_vector: bytes | None = None
    cache_status = "BYPASS"
    key_semantic_enabled = (
        api_key.semantic_cache_enabled
        if api_key.semantic_cache_enabled is not None
        else settings.semantic_cache_default_enabled
    )
    use_semantic_cache = (
        semantic_cache is not None and semantic_cache.enabled and key_semantic_enabled
    )

    async def _build_cache_hit_response(
        cached_response: dict[str, Any],
        *,
        hit_status: str,
        similarity_score: float | None = None,
    ) -> Response:
        reconciled = await _refund_reserved(0)
        effective_rl = rl_result
        if reconciled is not None:
            new_remaining, new_reset = reconciled
            effective_rl = rl_result.with_tpm_remaining(new_remaining, new_reset)

        hit_headers: dict[str, str] = {
            "X-GW-Provider": "cache",
            "X-GW-Model": str(cached_response.get("model") or candidate.model),
            "X-GW-Cache": hit_status,
            **effective_rl.headers(),
        }
        if similarity_score is not None:
            logger.info(
                "semantic_cache_hit",
                similarity_score=similarity_score,
                model=safe_model,
            )
            if settings.debug:
                hit_headers["X-GW-Similarity"] = f"{similarity_score:.6f}"

        hit_prompt, hit_completion, _ = _extract_completion_usage(cached_response, raw_messages)
        total_s = time.perf_counter() - req_start
        if metrics is not None:
            metrics.record_request(
                status=200,
                cache=hit_status,
                provider=safe_provider,
                model=safe_model,
                duration_seconds=total_s,
                overhead_seconds=total_s,
            )
            if payload.stream:
                metrics.record_ttfb(total_s)
            metrics.record_tokens(
                model=safe_model,
                prompt_tokens=hit_prompt,
                completion_tokens=hit_completion,
            )

        _enqueue_request_log(
            log_writer,
            request=request,
            api_key=api_key,
            requested_model=payload.model,
            resolved_provider=candidate.provider,
            resolved_model=str(cached_response.get("model") or candidate.model),
            route_reason=route_reason,
            cache_status=hit_status,
            similarity_score=similarity_score,
            status_code=200,
            stream=payload.stream,
            prompt_tokens=hit_prompt,
            completion_tokens=hit_completion,
            tokens_estimated=False,
            cost_usd=Decimal("0"),
            latency_ms=total_s * 1000.0,
            ttfb_ms=round(total_s * 1000.0, 3) if payload.stream else None,
        )

        if payload.stream:
            return StreamingResponse(
                replay_cached_sse(
                    cached_response,
                    include_usage=client_requested_usage,
                    chunk_delay_ms=settings.cache_stream_chunk_delay_ms,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", **hit_headers},
            )
        return JSONResponse(status_code=200, content=cached_response, headers=hit_headers)

    if eligibility.eligible:
        if exact_cache is not None:
            cache_hash = build_exact_cache_hash(
                cache_namespace=api_key.cache_namespace,
                model_alias=payload.model,
                messages=raw_messages,
                raw_payload=raw_request_payload,
            )
            cached_response = await exact_cache.get(redis_client, cache_hash)
            if cached_response is not None:
                return await _build_cache_hit_response(cached_response, hit_status="HIT-EXACT")

        if use_semantic_cache and semantic_cache is not None:
            last_user = extract_last_user_message(raw_messages)
            if last_user is not None:
                last_user_idx, last_user_text = last_user
                sem_context_hash = build_semantic_context_hash(
                    raw_messages, last_user_idx=last_user_idx
                )
                sem_params_hash = build_params_hash(raw_request_payload)
                sem_res = await semantic_cache.lookup(
                    redis_client,
                    namespace=api_key.cache_namespace,
                    model_alias=payload.model,
                    context_hash=sem_context_hash,
                    params_hash=sem_params_hash,
                    last_user_text=last_user_text,
                )
                sem_query_vector = sem_res.query_vector
                if sem_res.guard_rejected_reason is not None and metrics is not None:
                    metrics.record_semantic_guard_rejected(reason=sem_res.guard_rejected_reason)
                if sem_res.hit is not None and sem_res.similarity is not None:
                    sim_rounded = round(sem_res.similarity, 6)
                    return await _build_cache_hit_response(
                        sem_res.hit,
                        hit_status="HIT-SEMANTIC",
                        similarity_score=sim_rounded,
                    )

        cache_status = "MISS"

    upstream_payload = dict(raw_request_payload)
    upstream_payload["model"] = candidate.model
    gateway_headers = {
        "X-GW-Provider": candidate.provider,
        "X-GW-Model": candidate.model,
        "X-GW-Cache": cache_status,
        **rl_result.headers(),
    }

    retry_cfg = RetryConfig(
        connect_timeout_seconds=settings.upstream_connect_timeout_seconds,
        ttft_timeout_seconds=settings.upstream_ttft_timeout_seconds,
        stream_idle_timeout_seconds=settings.upstream_stream_idle_timeout_seconds,
        total_timeout_seconds=settings.upstream_total_timeout_seconds,
        max_retries=settings.upstream_max_retries,
        base_delay_seconds=settings.upstream_retry_base_delay_seconds,
        max_delay_seconds=settings.upstream_retry_max_delay_seconds,
        retry_after_max_seconds=settings.upstream_retry_after_max_seconds,
    )
    retry_clock: Callable[[], float] = getattr(request.app.state, "retry_clock", time.monotonic)
    retry_sleep: Callable[[float], Awaitable[None]] = getattr(
        request.app.state, "retry_sleep", asyncio.sleep
    )
    retry_rng: Callable[[], float] = getattr(request.app.state, "retry_rng", random.random)
    retry_budget: ProviderRetryBudget = getattr(
        request.app.state, "retry_budget", None
    ) or ProviderRetryBudget(
        ratio=settings.upstream_retry_budget_ratio,
        window_seconds=settings.upstream_retry_budget_window_seconds,
        min_allowance=settings.upstream_retry_budget_min_allowance,
        clock=retry_clock,
    )

    on_retry = (
        (lambda reason: metrics.record_retry(provider=safe_provider, reason=reason))
        if metrics is not None
        else None
    )
    on_timeout = (
        (lambda t_kind: metrics.record_timeout(timeout_type=t_kind))
        if metrics is not None
        else None
    )
    on_budget_exhausted = (
        (lambda: metrics.record_retry_budget_exhausted(provider=safe_provider))
        if metrics is not None
        else None
    )

    async def _record_disconnect(
        *, stream_flag: bool, overhead_s: float, retries_count: int
    ) -> Response:
        await _refund_reserved(0)
        elapsed_s = time.perf_counter() - req_start
        if metrics is not None:
            metrics.record_request(
                status=499,
                cache=cache_status,
                provider=safe_provider,
                model=safe_model,
                duration_seconds=elapsed_s,
                overhead_seconds=overhead_s,
            )
        _enqueue_request_log(
            log_writer,
            request=request,
            api_key=api_key,
            requested_model=payload.model,
            resolved_provider=candidate.provider,
            resolved_model=candidate.model,
            route_reason=route_reason,
            cache_status=cache_status,
            status_code=499,
            stream=stream_flag,
            prompt_tokens=0,
            completion_tokens=0,
            tokens_estimated=stream_flag,
            cost_usd=Decimal("0"),
            latency_ms=elapsed_s * 1000.0,
            retries=retries_count,
            error_type="client_disconnected",
        )
        return Response(status_code=499)

    def _record_upstream_failure(
        *,
        exc: ProviderError,
        stream_flag: bool,
        overhead_s: float,
        retries_count: int,
    ) -> GatewayError:
        mapped = _map_provider_error(exc)
        elapsed_s = time.perf_counter() - req_start
        if metrics is not None:
            metrics.record_upstream_error(
                provider=safe_provider,
                error_type=mapped.code or mapped.error_type,
            )
            metrics.record_request(
                status=mapped.status_code,
                cache=cache_status,
                provider=safe_provider,
                model=safe_model,
                duration_seconds=elapsed_s,
                overhead_seconds=overhead_s,
            )
        _enqueue_request_log(
            log_writer,
            request=request,
            api_key=api_key,
            requested_model=payload.model,
            resolved_provider=candidate.provider,
            resolved_model=candidate.model,
            route_reason=route_reason,
            cache_status=cache_status,
            status_code=mapped.status_code,
            stream=stream_flag,
            prompt_tokens=0,
            completion_tokens=0,
            tokens_estimated=False,
            cost_usd=Decimal("0"),
            latency_ms=elapsed_s * 1000.0,
            retries=retries_count,
            error_type=mapped.code or mapped.error_type,
        )
        return mapped

    if payload.stream:
        strip_usage_chunk = False
        if not client_requested_usage and models_config.supports_stream_usage(
            candidate.provider
        ):
            merged_options = (
                dict(client_stream_options) if isinstance(client_stream_options, dict) else {}
            )
            merged_options["include_usage"] = True
            upstream_payload["stream_options"] = merged_options
            strip_usage_chunk = True

        pre_stream_overhead_s = time.perf_counter() - req_start
        stream_deadline = retry_clock() + retry_cfg.total_timeout_seconds

        async def _stream_attempt(
            attempt_timeout: httpx.Timeout, attempt_remaining: float
        ) -> OpenedUpstreamStream:
            raw_stream = await provider.stream_chat_completion(
                upstream_payload, timeout=attempt_timeout
            )
            return await open_stream_with_first_chunk(
                raw_stream,
                provider_name=candidate.provider,
                ttft_timeout_seconds=retry_cfg.ttft_timeout_seconds,
                total_remaining_seconds=attempt_remaining,
                strip_usage_chunk=strip_usage_chunk,
                clock=retry_clock,
            )

        try:
            retry_outcome = await execute_with_retry(
                request=request,
                provider_name=candidate.provider,
                config=retry_cfg,
                budget=retry_budget,
                attempt_fn=_stream_attempt,
                is_stream=True,
                clock=retry_clock,
                sleep_fn=retry_sleep,
                rng=retry_rng,
                on_retry=on_retry,
                on_timeout=on_timeout,
                on_budget_exhausted=on_budget_exhausted,
            )
        except ClientDisconnectedError as disc:
            return await _record_disconnect(
                stream_flag=True,
                overhead_s=pre_stream_overhead_s,
                retries_count=disc.retries,
            )
        except asyncio.CancelledError:
            await _refund_reserved(0)
            raise
        except RetryExecutionError as r_exc:
            await _refund_reserved(0)
            mapped = _record_upstream_failure(
                exc=r_exc.error,
                stream_flag=True,
                overhead_s=pre_stream_overhead_s,
                retries_count=r_exc.retries,
            )
            raise mapped from r_exc.error

        opened_stream = retry_outcome.value
        stream_retries = retry_outcome.retries

        if await request.is_disconnected():
            await opened_stream.upstream.aclose()
            return await _record_disconnect(
                stream_flag=True,
                overhead_s=pre_stream_overhead_s,
                retries_count=stream_retries,
            )

        async def _on_stream_complete(outcome: StreamOutcome) -> None:
            usage = outcome.usage
            await _refund_reserved(usage.total_tokens)
            if eligibility.eligible and outcome.completion_response is not None:
                if exact_cache is not None and cache_hash is not None:
                    await exact_cache.set(redis_client, cache_hash, outcome.completion_response)
                if (
                    use_semantic_cache
                    and semantic_cache is not None
                    and sem_context_hash is not None
                    and sem_params_hash is not None
                    and last_user_text is not None
                ):
                    await semantic_cache.store(
                        redis_client,
                        namespace=api_key.cache_namespace,
                        model_alias=payload.model,
                        context_hash=sem_context_hash,
                        params_hash=sem_params_hash,
                        last_user_text=last_user_text,
                        response=outcome.completion_response,
                        query_vector=sem_query_vector,
                    )

            cost_usd = pricing_config.compute_cost_usd(
                candidate.model, usage.prompt_tokens, usage.completion_tokens
            )
            error_type = outcome.stream_error or (
                "client_disconnected" if outcome.cancelled else None
            )
            total_s = time.perf_counter() - req_start
            if metrics is not None:
                metrics.record_request(
                    status=200,
                    cache=cache_status,
                    provider=safe_provider,
                    model=safe_model,
                    duration_seconds=total_s,
                    overhead_seconds=pre_stream_overhead_s,
                )
                if outcome.ttfb_ms is not None:
                    metrics.record_ttfb(outcome.ttfb_ms / 1000.0)
                metrics.record_tokens(
                    model=safe_model,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                )
                metrics.record_cost(model=safe_model, cost_usd=float(cost_usd))
                if outcome.stream_timeout_kind is not None:
                    metrics.record_timeout(timeout_type=outcome.stream_timeout_kind)
                if outcome.stream_error:
                    metrics.record_upstream_error(
                        provider=safe_provider,
                        error_type=outcome.stream_error_code or outcome.stream_error,
                    )
            _enqueue_request_log(
                log_writer,
                request=request,
                api_key=api_key,
                requested_model=payload.model,
                resolved_provider=candidate.provider,
                resolved_model=candidate.model,
                route_reason=route_reason,
                cache_status=cache_status,
                status_code=200,
                stream=True,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                tokens_estimated=usage.tokens_estimated,
                cost_usd=cost_usd,
                latency_ms=total_s * 1000.0,
                ttfb_ms=outcome.ttfb_ms,
                retries=stream_retries,
                error_type=error_type,
            )

        return StreamingResponse(
            stream_upstream_sse(
                request=request,
                upstream=opened_stream,
                messages_payload=raw_messages,
                provider_name=candidate.provider,
                model_name=candidate.model,
                on_complete=_on_stream_complete,
                strip_usage_chunk=strip_usage_chunk,
                idle_timeout_seconds=retry_cfg.stream_idle_timeout_seconds,
                deadline_monotonic=stream_deadline,
                clock=retry_clock,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", **gateway_headers},
        )

    async def _non_stream_attempt(
        attempt_timeout: httpx.Timeout, _attempt_remaining: float
    ) -> dict[str, Any]:
        return await provider.chat_completion(upstream_payload, timeout=attempt_timeout)

    pre_upstream_elapsed_s = time.perf_counter() - req_start
    try:
        ns_outcome = await execute_with_retry(
            request=request,
            provider_name=candidate.provider,
            config=retry_cfg,
            budget=retry_budget,
            attempt_fn=_non_stream_attempt,
            clock=retry_clock,
            sleep_fn=retry_sleep,
            rng=retry_rng,
            on_retry=on_retry,
            on_timeout=on_timeout,
            on_budget_exhausted=on_budget_exhausted,
        )
    except ClientDisconnectedError as disc:
        return await _record_disconnect(
            stream_flag=False,
            overhead_s=pre_upstream_elapsed_s,
            retries_count=disc.retries,
        )
    except asyncio.CancelledError:
        await _refund_reserved(0)
        raise
    except RetryExecutionError as r_exc:
        await _refund_reserved(0)
        total_s = time.perf_counter() - req_start
        overhead_s = max(0.0, pre_upstream_elapsed_s)
        mapped = _record_upstream_failure(
            exc=r_exc.error,
            stream_flag=False,
            overhead_s=overhead_s,
            retries_count=r_exc.retries,
        )
        raise mapped from r_exc.error

    result = ns_outcome.value
    ns_retries = ns_outcome.retries
    upstream_elapsed = ns_outcome.upstream_elapsed_s
    if eligibility.eligible:
        if exact_cache is not None and cache_hash is not None:
            await exact_cache.set(redis_client, cache_hash, result)
        if (
            use_semantic_cache
            and semantic_cache is not None
            and sem_context_hash is not None
            and sem_params_hash is not None
            and last_user_text is not None
        ):
            await semantic_cache.store(
                redis_client,
                namespace=api_key.cache_namespace,
                model_alias=payload.model,
                context_hash=sem_context_hash,
                params_hash=sem_params_hash,
                last_user_text=last_user_text,
                response=result,
                query_vector=sem_query_vector,
            )

    prompt_tokens, completion_tokens, tokens_estimated = _extract_completion_usage(
        result, raw_messages
    )
    actual_tokens = prompt_tokens + completion_tokens
    reconciled = await _refund_reserved(actual_tokens)
    if reconciled is not None:
        new_remaining, new_reset = reconciled
        rl_result = rl_result.with_tpm_remaining(new_remaining, new_reset)
        gateway_headers.update(rl_result.headers())

    cost_usd = pricing_config.compute_cost_usd(
        candidate.model, prompt_tokens, completion_tokens
    )
    total_s = time.perf_counter() - req_start
    overhead_s = max(0.0, total_s - upstream_elapsed)
    if metrics is not None:
        metrics.record_request(
            status=200,
            cache=cache_status,
            provider=safe_provider,
            model=safe_model,
            duration_seconds=total_s,
            overhead_seconds=overhead_s,
        )
        metrics.record_tokens(
            model=safe_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        metrics.record_cost(model=safe_model, cost_usd=float(cost_usd))

    _enqueue_request_log(
        log_writer,
        request=request,
        api_key=api_key,
        requested_model=payload.model,
        resolved_provider=candidate.provider,
        resolved_model=candidate.model,
        route_reason=route_reason,
        cache_status=cache_status,
        status_code=200,
        stream=False,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_estimated=tokens_estimated,
        cost_usd=cost_usd,
        latency_ms=total_s * 1000.0,
        retries=ns_retries,
    )
    return JSONResponse(status_code=200, content=result, headers=gateway_headers)
