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
    ServiceUnavailableError,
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
from app.pipeline.circuit_breaker import CircuitBreaker
from app.pipeline.fallback import (
    FallbackExecutionError,
    execute_with_fallback,
)
from app.pipeline.fallback import should_skip_candidate as default_should_skip_candidate
from app.pipeline.ratelimit import RPMRateLimiter
from app.pipeline.retry import (
    ClientDisconnectedError,
    ProviderRetryBudget,
    RetryConfig,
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
from app.providers.base import BaseProvider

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


def _resolve_candidates(
    alias_name: str, models_config: ModelsConfig
) -> tuple[list[CandidateConfig], str]:
    """Resolve a requested model alias to `(ordered_candidates, route_reason)`."""
    alias = models_config.get_alias(alias_name)
    if alias is None:
        raise BadRequestError(
            f"Unknown model alias '{alias_name}'",
            code="model_not_found",
            param="model",
        )

    if alias.candidates:
        return list(alias.candidates), "direct"

    # Simple default for routed aliases (e.g. `auto`) until rule-based routing lands in S21.
    target_alias_name = alias.tiers.get("cheap") or next(iter(alias.tiers.values()))
    target_alias = models_config.get_alias(target_alias_name)
    if target_alias is None or not target_alias.candidates:
        raise BadRequestError(
            f"Alias '{alias_name}' tier '{target_alias_name}' has no candidates",
            code="invalid_model_config",
            param="model",
        )
    return list(target_alias.candidates), f"{alias_name}:default_{target_alias_name}"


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
    if exc.status_code in {400, 413, 422}:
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
    fallback_used: bool = False,
    attempted_candidates: int | None = None,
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
            fallback_used=fallback_used,
            attempted_candidates=attempted_candidates,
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
        candidates, route_reason = _resolve_candidates(payload.model, models_config)
        primary_candidate = candidates[0]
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

    primary_safe_provider = sanitize_provider_label(primary_candidate.provider, models_config)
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
            "X-GW-Model": str(cached_response.get("model") or primary_candidate.model),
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
                provider=primary_safe_provider,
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
            resolved_provider=primary_candidate.provider,
            resolved_model=str(cached_response.get("model") or primary_candidate.model),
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

    fallback_disabled = request.headers.get("x-gw-fallback", "").strip().lower() == "off"
    skip_candidate_fn: Callable[[CandidateConfig], bool | Awaitable[bool]] = getattr(
        request.app.state, "should_skip_candidate", default_should_skip_candidate
    )
    breaker: CircuitBreaker | None = getattr(request.app.state, "circuit_breaker", None)
    active_breaker: CircuitBreaker | None = (
        breaker
        if (breaker is not None and skip_candidate_fn == breaker.should_skip_candidate)
        else None
    )

    def _build_candidate_provider(cand: CandidateConfig) -> BaseProvider:
        return build_provider(
            cand.provider,
            settings,
            http_client,
            base_url_override=cand.base_url,
        )

    def _prepare_candidate_payload(cand: CandidateConfig) -> tuple[dict[str, Any], bool]:
        cand_payload = dict(raw_request_payload)
        cand_payload["model"] = cand.model
        strip_usage = False
        if (
            payload.stream
            and not client_requested_usage
            and models_config.supports_stream_usage(cand.provider)
        ):
            merged_options = (
                dict(client_stream_options) if isinstance(client_stream_options, dict) else {}
            )
            merged_options["include_usage"] = True
            cand_payload["stream_options"] = merged_options
            strip_usage = True
        return cand_payload, strip_usage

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
        (
            lambda prov_name, reason: metrics.record_retry(
                provider=sanitize_provider_label(prov_name, models_config), reason=reason
            )
        )
        if metrics is not None
        else None
    )
    on_timeout = (
        (lambda t_kind: metrics.record_timeout(timeout_type=t_kind))
        if metrics is not None
        else None
    )
    on_budget_exhausted = (
        (
            lambda prov_name: metrics.record_retry_budget_exhausted(
                provider=sanitize_provider_label(prov_name, models_config)
            )
        )
        if metrics is not None
        else None
    )
    on_fallback = (
        (
            lambda from_p, to_p, reason: metrics.record_fallback(
                from_provider=sanitize_provider_label(from_p, models_config),
                to_provider=sanitize_provider_label(to_p, models_config),
                reason=reason,
            )
        )
        if metrics is not None
        else None
    )

    async def _record_disconnect(
        *,
        stream_flag: bool,
        overhead_s: float,
        retries_count: int,
        attempts_count: int,
        attempted_candidates: int,
        candidate_ref: CandidateConfig,
    ) -> Response:
        await _refund_reserved(0)
        elapsed_s = time.perf_counter() - req_start
        safe_cand_provider = sanitize_provider_label(candidate_ref.provider, models_config)
        if metrics is not None:
            if attempts_count > 0:
                metrics.record_attempts(attempts_count)
            metrics.record_request(
                status=499,
                cache=cache_status,
                provider=safe_cand_provider,
                model=safe_model,
                duration_seconds=elapsed_s,
                overhead_seconds=overhead_s,
            )
        _enqueue_request_log(
            log_writer,
            request=request,
            api_key=api_key,
            requested_model=payload.model,
            resolved_provider=candidate_ref.provider,
            resolved_model=candidate_ref.model,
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
            fallback_used=attempted_candidates > 1,
            attempted_candidates=attempted_candidates,
            error_type="client_disconnected",
        )
        return Response(status_code=499)

    def _record_upstream_failure(
        *,
        exc: ProviderError,
        stream_flag: bool,
        overhead_s: float,
        retries_count: int,
        attempts_count: int,
        attempted_candidates: int,
        fallback_used: bool,
        candidate_ref: CandidateConfig,
    ) -> GatewayError:
        mapped = _map_provider_error(exc)
        elapsed_s = time.perf_counter() - req_start
        safe_cand_provider = sanitize_provider_label(candidate_ref.provider, models_config)
        if metrics is not None:
            metrics.record_attempts(attempts_count)
            metrics.record_upstream_error(
                provider=safe_cand_provider,
                error_type=mapped.code or mapped.error_type,
            )
            metrics.record_request(
                status=mapped.status_code,
                cache=cache_status,
                provider=safe_cand_provider,
                model=safe_model,
                duration_seconds=elapsed_s,
                overhead_seconds=overhead_s,
            )
        _enqueue_request_log(
            log_writer,
            request=request,
            api_key=api_key,
            requested_model=payload.model,
            resolved_provider=candidate_ref.provider,
            resolved_model=candidate_ref.model,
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
            fallback_used=fallback_used,
            attempted_candidates=attempted_candidates,
            error_type=mapped.code or mapped.error_type,
        )
        return mapped

    def _handle_all_circuits_open(
        *,
        fb_exc: FallbackExecutionError,
        stream_flag: bool,
        overhead_s: float,
    ) -> ServiceUnavailableError:
        elapsed_s = time.perf_counter() - req_start
        retry_after = max(1, fb_exc.min_retry_after_seconds)
        if metrics is not None:
            metrics.record_request(
                status=503,
                cache=cache_status,
                provider="none",
                model=safe_model,
                duration_seconds=elapsed_s,
                overhead_seconds=overhead_s,
            )
        _enqueue_request_log(
            log_writer,
            request=request,
            api_key=api_key,
            requested_model=payload.model,
            resolved_provider=None,
            resolved_model=None,
            route_reason=route_reason,
            cache_status=cache_status,
            status_code=503,
            stream=stream_flag,
            prompt_tokens=0,
            completion_tokens=0,
            tokens_estimated=False,
            cost_usd=Decimal("0"),
            latency_ms=elapsed_s * 1000.0,
            retries=0,
            fallback_used=False,
            attempted_candidates=0,
            error_type="circuit_open",
        )
        return ServiceUnavailableError(
            "All upstream providers unavailable",
            code="circuit_open",
            headers={
                "Retry-After": str(retry_after),
                "X-GW-Cache": cache_status,
                **rl_result.headers(),
            },
        )

    if payload.stream:
        pre_stream_overhead_s = time.perf_counter() - req_start

        async def _stream_attempt(
            cand: CandidateConfig,
            prov: BaseProvider,
            attempt_timeout: httpx.Timeout,
            attempt_remaining: float,
        ) -> tuple[OpenedUpstreamStream, bool]:
            cand_payload, strip_usage = _prepare_candidate_payload(cand)
            raw_stream = await prov.stream_chat_completion(
                cand_payload, timeout=attempt_timeout
            )
            opened = await open_stream_with_first_chunk(
                raw_stream,
                provider_name=cand.provider,
                ttft_timeout_seconds=retry_cfg.ttft_timeout_seconds,
                total_remaining_seconds=attempt_remaining,
                strip_usage_chunk=strip_usage,
                clock=retry_clock,
            )
            return opened, strip_usage

        try:
            stream_fb = await execute_with_fallback(
                request=request,
                candidates=candidates,
                fallback_disabled=fallback_disabled,
                settings=settings,
                retry_cfg=retry_cfg,
                budget=retry_budget,
                provider_builder=_build_candidate_provider,
                attempt_fn=_stream_attempt,
                is_stream=True,
                skip_candidate_fn=skip_candidate_fn,
                circuit_breaker=active_breaker,
                clock=retry_clock,
                sleep_fn=retry_sleep,
                rng=retry_rng,
                on_retry=on_retry,
                on_timeout=on_timeout,
                on_budget_exhausted=on_budget_exhausted,
                on_fallback=on_fallback,
            )
        except ClientDisconnectedError as disc:
            return await _record_disconnect(
                stream_flag=True,
                overhead_s=pre_stream_overhead_s,
                retries_count=disc.retries,
                attempts_count=disc.attempts,
                attempted_candidates=disc.attempted_candidates,
                candidate_ref=primary_candidate,
            )
        except asyncio.CancelledError:
            await _refund_reserved(0)
            raise
        except FallbackExecutionError as fb_exc:
            await _refund_reserved(0)
            if fb_exc.all_skipped:
                raise _handle_all_circuits_open(
                    fb_exc=fb_exc,
                    stream_flag=True,
                    overhead_s=pre_stream_overhead_s,
                ) from fb_exc
            mapped = _record_upstream_failure(
                exc=fb_exc.error,
                stream_flag=True,
                overhead_s=pre_stream_overhead_s,
                retries_count=fb_exc.retries,
                attempts_count=fb_exc.attempts,
                attempted_candidates=fb_exc.attempted_candidates,
                fallback_used=fb_exc.fallback_used,
                candidate_ref=fb_exc.last_candidate or primary_candidate,
            )
            raise mapped from fb_exc.error

        opened_stream, strip_usage_chunk = stream_fb.value
        winning_cand = stream_fb.candidate
        winning_safe_provider = sanitize_provider_label(winning_cand.provider, models_config)
        stream_retries = stream_fb.retries
        stream_attempts = stream_fb.attempts
        stream_attempted_cands = stream_fb.attempted_candidates
        stream_fallback_used = stream_fb.fallback_used
        stream_deadline = stream_fb.total_deadline
        winning_probe_token = stream_fb.circuit_probe_token
        gateway_headers = {
            "X-GW-Provider": winning_cand.provider,
            "X-GW-Model": winning_cand.model,
            "X-GW-Cache": cache_status,
            **rl_result.headers(),
        }

        if await request.is_disconnected():
            await opened_stream.upstream.aclose()
            if active_breaker is not None and winning_probe_token:
                await active_breaker.release_probe(winning_cand, winning_probe_token)
            return await _record_disconnect(
                stream_flag=True,
                overhead_s=pre_stream_overhead_s,
                retries_count=stream_retries,
                attempts_count=stream_attempts,
                attempted_candidates=stream_attempted_cands,
                candidate_ref=winning_cand,
            )

        async def _on_stream_complete(outcome: StreamOutcome) -> None:
            if active_breaker is not None:
                if outcome.stream_error is not None:
                    with anyio.CancelScope(shield=True):
                        await active_breaker.record_attempt_result(
                            winning_cand,
                            is_failure=True,
                            probe_token=winning_probe_token,
                        )
                elif outcome.cancelled:
                    if winning_probe_token:
                        with anyio.CancelScope(shield=True):
                            await active_breaker.release_probe(
                                winning_cand, winning_probe_token
                            )
                else:
                    with anyio.CancelScope(shield=True):
                        await active_breaker.record_attempt_result(
                            winning_cand,
                            is_failure=False,
                            probe_token=winning_probe_token,
                        )
            usage = outcome.usage
            await _refund_reserved(usage.total_tokens)
            allow_cache_write = eligibility.eligible and (
                not stream_fallback_used or settings.cache_fallback_responses
            )
            if allow_cache_write and outcome.completion_response is not None:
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
                winning_cand.model, usage.prompt_tokens, usage.completion_tokens
            )
            error_type = outcome.stream_error or (
                "client_disconnected" if outcome.cancelled else None
            )
            total_s = time.perf_counter() - req_start
            if metrics is not None:
                metrics.record_attempts(stream_attempts)
                metrics.record_request(
                    status=200,
                    cache=cache_status,
                    provider=winning_safe_provider,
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
                        provider=winning_safe_provider,
                        error_type=outcome.stream_error_code or outcome.stream_error,
                    )
            _enqueue_request_log(
                log_writer,
                request=request,
                api_key=api_key,
                requested_model=payload.model,
                resolved_provider=winning_cand.provider,
                resolved_model=winning_cand.model,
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
                fallback_used=stream_fallback_used,
                attempted_candidates=stream_attempted_cands,
                error_type=error_type,
            )

        return StreamingResponse(
            stream_upstream_sse(
                request=request,
                upstream=opened_stream,
                messages_payload=raw_messages,
                provider_name=winning_cand.provider,
                model_name=winning_cand.model,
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
        cand: CandidateConfig,
        prov: BaseProvider,
        attempt_timeout: httpx.Timeout,
        _attempt_remaining: float,
    ) -> dict[str, Any]:
        cand_payload, _ = _prepare_candidate_payload(cand)
        return await prov.chat_completion(cand_payload, timeout=attempt_timeout)

    pre_upstream_elapsed_s = time.perf_counter() - req_start
    try:
        ns_fb = await execute_with_fallback(
            request=request,
            candidates=candidates,
            fallback_disabled=fallback_disabled,
            settings=settings,
            retry_cfg=retry_cfg,
            budget=retry_budget,
            provider_builder=_build_candidate_provider,
            attempt_fn=_non_stream_attempt,
            skip_candidate_fn=skip_candidate_fn,
            circuit_breaker=active_breaker,
            clock=retry_clock,
            sleep_fn=retry_sleep,
            rng=retry_rng,
            on_retry=on_retry,
            on_timeout=on_timeout,
            on_budget_exhausted=on_budget_exhausted,
            on_fallback=on_fallback,
        )
    except ClientDisconnectedError as disc:
        return await _record_disconnect(
            stream_flag=False,
            overhead_s=pre_upstream_elapsed_s,
            retries_count=disc.retries,
            attempts_count=disc.attempts,
            attempted_candidates=disc.attempted_candidates,
            candidate_ref=primary_candidate,
        )
    except asyncio.CancelledError:
        await _refund_reserved(0)
        raise
    except FallbackExecutionError as fb_exc:
        await _refund_reserved(0)
        if fb_exc.all_skipped:
            raise _handle_all_circuits_open(
                fb_exc=fb_exc,
                stream_flag=False,
                overhead_s=max(0.0, pre_upstream_elapsed_s),
            ) from fb_exc
        mapped = _record_upstream_failure(
            exc=fb_exc.error,
            stream_flag=False,
            overhead_s=max(0.0, pre_upstream_elapsed_s),
            retries_count=fb_exc.retries,
            attempts_count=fb_exc.attempts,
            attempted_candidates=fb_exc.attempted_candidates,
            fallback_used=fb_exc.fallback_used,
            candidate_ref=fb_exc.last_candidate or primary_candidate,
        )
        raise mapped from fb_exc.error

    result = ns_fb.value
    winning_cand = ns_fb.candidate
    winning_safe_provider = sanitize_provider_label(winning_cand.provider, models_config)
    ns_retries = ns_fb.retries
    ns_attempts = ns_fb.attempts
    ns_attempted_cands = ns_fb.attempted_candidates
    ns_fallback_used = ns_fb.fallback_used
    upstream_elapsed = ns_fb.upstream_elapsed_s

    allow_cache_write = eligibility.eligible and (
        not ns_fallback_used or settings.cache_fallback_responses
    )
    if allow_cache_write:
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

    gateway_headers = {
        "X-GW-Provider": winning_cand.provider,
        "X-GW-Model": winning_cand.model,
        "X-GW-Cache": cache_status,
        **rl_result.headers(),
    }

    cost_usd = pricing_config.compute_cost_usd(
        winning_cand.model, prompt_tokens, completion_tokens
    )
    total_s = time.perf_counter() - req_start
    overhead_s = max(0.0, total_s - upstream_elapsed)
    if metrics is not None:
        metrics.record_attempts(ns_attempts)
        metrics.record_request(
            status=200,
            cache=cache_status,
            provider=winning_safe_provider,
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
        resolved_provider=winning_cand.provider,
        resolved_model=winning_cand.model,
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
        fallback_used=ns_fallback_used,
        attempted_candidates=ns_attempted_cands,
    )
    return JSONResponse(status_code=200, content=result, headers=gateway_headers)
