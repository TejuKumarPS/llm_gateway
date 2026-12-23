"""Ordered provider fallback chains, bounded total attempts, and S19 breaker hook."""

import asyncio
import inspect
import math
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx
import structlog
from fastapi import Request

from app.core.config import CandidateConfig, Settings
from app.core.errors import UpstreamError
from app.pipeline.circuit_breaker import CircuitAcquireDecision, CircuitBreaker
from app.pipeline.retry import (
    ClientDisconnectedError,
    ProviderRetryBudget,
    RetryConfig,
    RetryExecutionError,
    execute_with_retry,
)
from app.providers.base import BaseProvider, ProviderError

logger = structlog.get_logger(__name__)

# Status codes indicating a bad client request rather than candidate failure.
_NON_FALLBACK_CLIENT_STATUSES = frozenset({400, 413, 422})
# Status codes for candidate auth/config/model error; skip retry, fall back at once.
_FALLBACK_MISCONFIG_STATUSES = frozenset({401, 403, 404})


def should_skip_candidate(candidate: CandidateConfig) -> bool:
    """S19 circuit-breaker plug-in hook (always returns False in S18)."""
    del candidate
    return False


def should_fallback_on_error(exc: ProviderError) -> bool:
    """Return True if a candidate failure should fall back to the next candidate."""
    if exc.status_code in _NON_FALLBACK_CLIENT_STATUSES:
        return False
    if exc.retryable:
        return True
    if exc.status_code in _FALLBACK_MISCONFIG_STATUSES:
        return True
    if exc.error_reason == "provider_not_configured":
        return True
    return exc.status_code >= 500


def classify_fallback_reason(exc: ProviderError) -> str:
    """Map a candidate-ending `ProviderError` to a fixed Prometheus fallback reason."""
    if exc.error_reason == "provider_not_configured":
        return "config_error"
    if exc.status_code in _FALLBACK_MISCONFIG_STATUSES:
        return str(exc.status_code)
    if exc.timeout_kind is not None or exc.status_code == 504:
        return "timeout"
    if exc.status_code == 429:
        return "429"
    if exc.error_reason == "connect_error":
        return "connect_error"
    if exc.status_code >= 500 or exc.error_reason == "5xx":
        return "5xx"
    return "unknown"


@dataclass(slots=True)
class FallbackOutcome[T]:
    """Result from executing a candidate chain together with accounting telemetry."""

    value: T
    candidate: CandidateConfig
    candidate_index: int
    fallback_used: bool
    attempted_candidates: int
    retries: int
    attempts: int
    upstream_elapsed_s: float
    total_deadline: float
    circuit_probe_token: str = ""


class FallbackExecutionError(Exception):
    """Terminal failure across the candidate chain."""

    def __init__(
        self,
        error: ProviderError,
        *,
        last_candidate: CandidateConfig | None,
        fallback_used: bool,
        attempted_candidates: int,
        retries: int,
        attempts: int,
        all_skipped: bool = False,
        min_retry_after_seconds: int = 1,
    ) -> None:
        super().__init__(error.message)
        self.error = error
        self.last_candidate = last_candidate
        self.fallback_used = fallback_used
        self.attempted_candidates = attempted_candidates
        self.retries = retries
        self.attempts = attempts
        self.all_skipped = all_skipped
        self.min_retry_after_seconds = max(1, min_retry_after_seconds)


async def execute_with_fallback[T](
    *,
    request: Request,
    candidates: list[CandidateConfig],
    fallback_disabled: bool,
    settings: Settings,
    retry_cfg: RetryConfig,
    budget: ProviderRetryBudget,
    provider_builder: Callable[[CandidateConfig], BaseProvider],
    attempt_fn: Callable[[CandidateConfig, BaseProvider, httpx.Timeout, float], Awaitable[T]],
    is_stream: bool = False,
    skip_candidate_fn: Callable[[CandidateConfig], bool | Awaitable[bool]] | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
    on_retry: Callable[[str, str], None] | None = None,
    on_timeout: Callable[[str], None] | None = None,
    on_budget_exhausted: Callable[[str], None] | None = None,
    on_fallback: Callable[[str, str, str], None] | None = None,
) -> FallbackOutcome[T]:
    """Execute ordered candidates within shared total deadline, candidate cap, and attempt cap."""
    active_chain = candidates[:1] if fallback_disabled else list(candidates)
    skip_hook = skip_candidate_fn or should_skip_candidate

    chain_start = clock()
    total_deadline = chain_start + settings.upstream_total_timeout_seconds
    max_total_attempts = max(1, settings.max_total_attempts)
    candidate_timeout = max(0.001, settings.upstream_candidate_timeout_seconds)

    total_attempts = 0
    total_retries = 0
    attempted_candidates = 0
    last_error: ProviderError | None = None
    last_candidate: CandidateConfig | None = None
    all_skipped = True
    min_open_remaining_s: float | None = None

    async def _call_custom_skip(cand: CandidateConfig) -> bool:
        res = skip_hook(cand)
        if inspect.isawaitable(res):
            return bool(await res)
        return bool(res)

    async def _peek_skip(cand: CandidateConfig) -> bool:
        if circuit_breaker is not None:
            return await circuit_breaker.peek_will_skip(cand)
        return await _call_custom_skip(cand)

    async def _acquire_candidate(cand: CandidateConfig) -> CircuitAcquireDecision:
        if circuit_breaker is not None:
            return await circuit_breaker.acquire_candidate(cand)
        skipped = await _call_custom_skip(cand)
        return CircuitAcquireDecision(skip=skipped, state="open" if skipped else "closed")

    async def _next_eligible(start_idx: int) -> CandidateConfig | None:
        for cand in active_chain[start_idx + 1 :]:
            if not await _peek_skip(cand):
                return cand
        return None

    for idx, candidate in enumerate(active_chain):
        decision = await _acquire_candidate(candidate)
        if decision.skip:
            if decision.remaining_open_seconds > 0.0 and (
                min_open_remaining_s is None
                or decision.remaining_open_seconds < min_open_remaining_s
            ):
                min_open_remaining_s = decision.remaining_open_seconds
            if on_fallback is not None:
                next_cand = await _next_eligible(idx)
                if next_cand is not None:
                    on_fallback(candidate.provider, next_cand.provider, "circuit_open")
            continue
        all_skipped = False

        attempts_left = max_total_attempts - total_attempts
        if attempts_left <= 0:
            break

        total_remaining = total_deadline - clock()
        if total_remaining <= 0.0:
            if decision.is_probe and circuit_breaker is not None:
                await circuit_breaker.release_probe(candidate, decision.probe_token)
            if on_timeout is not None:
                on_timeout("total")
            deadline_err = ProviderError(
                f"Total request deadline ({settings.upstream_total_timeout_seconds}s) exceeded",
                provider=candidate.provider,
                status_code=504,
                retryable=False,
                timeout_kind="total",
                error_reason="timeout",
            )
            raise FallbackExecutionError(
                deadline_err,
                last_candidate=last_candidate or candidate,
                fallback_used=attempted_candidates > 1,
                attempted_candidates=attempted_candidates,
                retries=total_retries,
                attempts=total_attempts,
            )

        try:
            provider = provider_builder(candidate)
        except UpstreamError as cfg_exc:
            if circuit_breaker is not None:
                await circuit_breaker.record_attempt_result(
                    candidate, is_failure=True, probe_token=decision.probe_token
                )
            attempted_candidates += 1
            cfg_err = ProviderError(
                cfg_exc.message,
                provider=candidate.provider,
                status_code=401,
                retryable=False,
                error_reason=cfg_exc.code or "provider_not_configured",
            )
            last_error = cfg_err
            last_candidate = candidate
            next_cand = await _next_eligible(idx)
            if next_cand is not None and total_attempts < max_total_attempts:
                reason = classify_fallback_reason(cfg_err)
                if on_fallback is not None:
                    on_fallback(candidate.provider, next_cand.provider, reason)
                logger.warning(
                    "upstream_fallback_triggered",
                    from_provider=candidate.provider,
                    to_provider=next_cand.provider,
                    reason=reason,
                )
                continue
            break

        cand_budget_s = min(candidate_timeout, total_remaining)
        emit_total_timeout = cand_budget_s >= total_remaining
        remaining_candidates_after = 0
        for cand in active_chain[idx + 1 :]:
            if not await _peek_skip(cand):
                remaining_candidates_after += 1
        attempts_budget_for_cand = max(1, attempts_left - remaining_candidates_after)
        if decision.is_probe:
            cand_max_retries = 0
        else:
            cand_max_retries = min(retry_cfg.max_retries, attempts_budget_for_cand - 1)
        cand_cfg = RetryConfig(
            connect_timeout_seconds=retry_cfg.connect_timeout_seconds,
            ttft_timeout_seconds=retry_cfg.ttft_timeout_seconds,
            stream_idle_timeout_seconds=retry_cfg.stream_idle_timeout_seconds,
            total_timeout_seconds=cand_budget_s,
            max_retries=cand_max_retries,
            base_delay_seconds=retry_cfg.base_delay_seconds,
            max_delay_seconds=retry_cfg.max_delay_seconds,
            retry_after_max_seconds=retry_cfg.retry_after_max_seconds,
        )

        async def _candidate_attempt(
            attempt_timeout: httpx.Timeout,
            attempt_remaining: float,
            *,
            _cand: CandidateConfig = candidate,
            _prov: BaseProvider = provider,
        ) -> T:
            return await attempt_fn(_cand, _prov, attempt_timeout, attempt_remaining)

        async def _on_attempt_outcome(
            is_failure: bool,
            *,
            _cand: CandidateConfig = candidate,
            _token: str = decision.probe_token,
        ) -> None:
            if circuit_breaker is not None:
                await circuit_breaker.record_attempt_result(
                    _cand, is_failure=is_failure, probe_token=_token
                )

        async def _on_attempt_ignored(
            *,
            _cand: CandidateConfig = candidate,
            _token: str = decision.probe_token,
        ) -> None:
            if circuit_breaker is not None and _token:
                await circuit_breaker.release_probe(_cand, _token)

        try:
            outcome = await execute_with_retry(
                request=request,
                provider_name=candidate.provider,
                config=cand_cfg,
                budget=budget,
                attempt_fn=_candidate_attempt,
                is_stream=is_stream,
                emit_total_timeout=emit_total_timeout,
                defer_success_outcome=is_stream,
                clock=clock,
                sleep_fn=sleep_fn,
                rng=rng,
                on_retry=(
                    (lambda reason, _p=candidate.provider: on_retry(_p, reason))
                    if on_retry is not None
                    else None
                ),
                on_timeout=on_timeout,
                on_budget_exhausted=(
                    (lambda _p=candidate.provider: on_budget_exhausted(_p))
                    if on_budget_exhausted is not None
                    else None
                ),
                on_attempt_outcome=_on_attempt_outcome if circuit_breaker is not None else None,
                on_attempt_ignored=_on_attempt_ignored if circuit_breaker is not None else None,
            )
        except ClientDisconnectedError as disc:
            raise ClientDisconnectedError(
                retries=total_retries + disc.retries,
                attempts=total_attempts + disc.attempts,
                attempted_candidates=attempted_candidates + 1,
            ) from disc
        except RetryExecutionError as r_exc:
            attempted_candidates += 1
            total_retries += r_exc.retries
            total_attempts += r_exc.attempts
            last_error = r_exc.error
            last_candidate = candidate

            remaining_total_after = total_deadline - clock()
            if remaining_total_after <= 0.0:
                if not emit_total_timeout and on_timeout is not None:
                    on_timeout("total")
                total_err = ProviderError(
                    f"Total request deadline ({settings.upstream_total_timeout_seconds}s) exceeded",
                    provider=candidate.provider,
                    status_code=504,
                    retryable=False,
                    timeout_kind="total",
                    error_reason="timeout",
                )
                raise FallbackExecutionError(
                    total_err,
                    last_candidate=candidate,
                    fallback_used=attempted_candidates > 1,
                    attempted_candidates=attempted_candidates,
                    retries=total_retries,
                    attempts=total_attempts,
                ) from r_exc.error

            if not should_fallback_on_error(r_exc.error):
                break

            next_cand = await _next_eligible(idx)
            if next_cand is not None and total_attempts < max_total_attempts:
                reason = classify_fallback_reason(r_exc.error)
                if on_fallback is not None:
                    on_fallback(candidate.provider, next_cand.provider, reason)
                logger.warning(
                    "upstream_fallback_triggered",
                    from_provider=candidate.provider,
                    to_provider=next_cand.provider,
                    reason=reason,
                )
                continue
            break

        attempted_candidates += 1
        total_retries += outcome.retries
        total_attempts += outcome.attempts
        return FallbackOutcome(
            value=outcome.value,
            candidate=candidate,
            candidate_index=idx,
            fallback_used=idx > 0,
            attempted_candidates=attempted_candidates,
            retries=total_retries,
            attempts=total_attempts,
            upstream_elapsed_s=max(0.0, clock() - chain_start),
            total_deadline=total_deadline,
            circuit_probe_token=decision.probe_token,
        )

    if last_error is None:
        min_retry_after = (
            max(1, math.ceil(min_open_remaining_s))
            if min_open_remaining_s is not None
            else 1
        )
        fallback_err = ProviderError(
            "All upstream providers failed",
            provider=active_chain[-1].provider if active_chain else "none",
            status_code=502,
            retryable=False,
            error_reason="upstream_error",
        )
        raise FallbackExecutionError(
            fallback_err,
            last_candidate=last_candidate,
            fallback_used=attempted_candidates > 1,
            attempted_candidates=attempted_candidates,
            retries=total_retries,
            attempts=total_attempts,
            all_skipped=all_skipped,
            min_retry_after_seconds=min_retry_after,
        )

    if last_error.status_code == 504 and (total_deadline - clock()) > 0.0:
        last_error = ProviderError(
            f"All upstream candidates failed ({last_error.message})",
            provider=last_error.provider,
            status_code=502,
            retryable=False,
            error_reason="upstream_error",
        )

    raise FallbackExecutionError(
        last_error,
        last_candidate=last_candidate,
        fallback_used=attempted_candidates > 1,
        attempted_candidates=attempted_candidates,
        retries=total_retries,
        attempts=total_attempts,
    )
