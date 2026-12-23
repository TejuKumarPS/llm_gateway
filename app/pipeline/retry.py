"""Bounded upstream retries, full-jitter exponential backoff, total deadline, and retry budget."""

import asyncio
import contextlib
import math
import random
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import anyio
import httpx
import structlog
from fastapi import Request

from app.providers.base import ProviderError

logger = structlog.get_logger(__name__)

_DISCONNECT_FALLBACK_INTERVAL_S = 0.25


class ClientDisconnectedError(Exception):
    """Raised when the downstream client disconnects during an attempt or backoff sleep."""

    def __init__(
        self,
        *,
        retries: int = 0,
        attempts: int = 0,
        attempted_candidates: int = 1,
    ) -> None:
        super().__init__("Client disconnected")
        self.retries = retries
        self.attempts = attempts
        self.attempted_candidates = attempted_candidates


class RetryExecutionError(Exception):
    """Wraps a terminal `ProviderError` together with retry and attempt counts."""

    def __init__(
        self, error: ProviderError, *, retries: int = 0, attempts: int = 0
    ) -> None:
        super().__init__(error.message)
        self.error = error
        self.retries = retries
        self.attempts = attempts


@dataclass(frozen=True, slots=True)
class RetryConfig:
    """Timeout, backoff, and retry bounds derived from gateway `Settings`."""

    connect_timeout_seconds: float = 3.0
    ttft_timeout_seconds: float = 15.0
    stream_idle_timeout_seconds: float = 30.0
    total_timeout_seconds: float = 60.0
    max_retries: int = 2
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 5.0
    retry_after_max_seconds: float = 30.0


@dataclass(slots=True)
class RetryOutcome[T]:
    """Successful result returned by `execute_with_retry` plus attempt count telemetry."""

    value: T
    retries: int
    upstream_elapsed_s: float
    attempts: int = 1


class ProviderRetryBudget:
    """Per-provider sliding-window retry budget capping retries as a fraction of recent traffic."""

    def __init__(
        self,
        *,
        ratio: float = 0.20,
        window_seconds: float = 60.0,
        min_allowance: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ratio = ratio
        self.window_seconds = window_seconds
        self.min_allowance = min_allowance
        self.clock = clock
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._retries: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, provider: str, now: float) -> None:
        cutoff = now - self.window_seconds
        req_q = self._requests[provider]
        while req_q and req_q[0] < cutoff:
            req_q.popleft()
        ret_q = self._retries[provider]
        while ret_q and ret_q[0] < cutoff:
            ret_q.popleft()

    def record_request(self, provider: str) -> None:
        """Record one primary client request reaching `provider`."""
        now = self.clock()
        self._prune(provider, now)
        self._requests[provider].append(now)

    def try_consume_retry(self, provider: str) -> bool:
        """Return True and consume a retry slot if `provider` is within its retry budget."""
        now = self.clock()
        self._prune(provider, now)
        if self.ratio <= 0.0:
            return False
        req_count = len(self._requests[provider])
        allowed = max(self.min_allowance, math.floor(req_count * self.ratio))
        if len(self._retries[provider]) >= allowed:
            return False
        self._retries[provider].append(now)
        return True

    def stats(self, provider: str) -> tuple[int, int]:
        """Return `(recent_requests, recent_retries)` inside the current sliding window."""
        now = self.clock()
        self._prune(provider, now)
        return len(self._requests[provider]), len(self._retries[provider])


def classify_retry_reason(exc: ProviderError) -> str:
    """Map a retryable `ProviderError` onto a bounded Prometheus label."""
    if exc.timeout_kind is not None or exc.status_code == 504:
        return "timeout"
    if exc.status_code == 429:
        return "429"
    if exc.error_reason in {"connect_error", "timeout", "429", "5xx"}:
        return exc.error_reason
    if exc.status_code >= 500:
        return "5xx"
    return "unknown"


def build_attempt_timeout(
    config: RetryConfig, remaining_seconds: float, *, is_stream: bool = False
) -> httpx.Timeout:
    """Create a per-attempt `httpx.Timeout` clamped to `remaining_seconds`.

    Non-streaming requests read until `remaining_seconds` (full response generation);
    `ttft_timeout_seconds` applies only to the initial byte of streaming responses.
    """
    rem = max(0.001, remaining_seconds)
    conn = min(config.connect_timeout_seconds, rem)
    read_timeout = min(config.ttft_timeout_seconds, rem) if is_stream else rem
    write_timeout = min(config.ttft_timeout_seconds, rem) if is_stream else rem
    return httpx.Timeout(connect=conn, read=read_timeout, write=write_timeout, pool=conn)


def compute_backoff_delay(
    *,
    config: RetryConfig,
    retry_index: int,
    exc: ProviderError,
    remaining_deadline: float,
    rng: Callable[[], float] = random.random,
) -> float | None:
    """Compute sleep duration capped by `Retry-After` max and `remaining_deadline` (or None)."""
    if remaining_deadline <= 0.0:
        return None
    if exc.retry_after_seconds is not None:
        desired = min(max(0.0, exc.retry_after_seconds), config.retry_after_max_seconds)
    else:
        exp_cap = min(config.max_delay_seconds, config.base_delay_seconds * (2**retry_index))
        desired = max(0.0, rng() * exp_cap)
    return min(desired, remaining_deadline)


async def _watch_disconnect(request: Request) -> None:
    """Suspend directly on ASGI `receive()` until `http.disconnect` arrives (no polling loop)."""
    if await request.is_disconnected():
        return
    receive = getattr(request, "receive", None)
    if callable(receive):
        while True:
            message = await receive()
            if isinstance(message, dict) and message.get("type") == "http.disconnect":
                request._is_disconnected = True
                return
            if not message:
                # Fallback only for synthetic test doubles whose receive() does not suspend.
                await asyncio.sleep(_DISCONNECT_FALLBACK_INTERVAL_S)
                if await request.is_disconnected():
                    return
    else:
        while not await request.is_disconnected():
            await asyncio.sleep(_DISCONNECT_FALLBACK_INTERVAL_S)


async def _run_cancellable_with_disconnect[T](
    request: Request,
    coro: Awaitable[T],
) -> T:
    """Await `coro`, cancelling it immediately if `request.is_disconnected()` becomes True."""
    if await request.is_disconnected():
        close_coro = getattr(coro, "close", None)
        if callable(close_coro):
            close_coro()
        raise ClientDisconnectedError()

    work_task = asyncio.ensure_future(coro)
    disc_task = asyncio.create_task(_watch_disconnect(request))
    try:
        done, _ = await asyncio.wait(
            {work_task, disc_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if disc_task in done and work_task not in done:
            work_task.cancel()
            with contextlib.suppress(BaseException):
                await work_task
            raise ClientDisconnectedError()
        return await work_task
    except BaseException:
        if not work_task.done():
            work_task.cancel()
            with contextlib.suppress(BaseException):
                await work_task
        raise
    finally:
        if not disc_task.done():
            disc_task.cancel()
        with contextlib.suppress(BaseException):
            await disc_task


async def _sleep_with_disconnect(
    request: Request,
    delay_seconds: float,
    sleep_fn: Callable[[float], Awaitable[None]],
    *,
    retries: int,
    attempts: int,
) -> None:
    if await request.is_disconnected():
        raise ClientDisconnectedError(retries=retries, attempts=attempts)
    try:
        await _run_cancellable_with_disconnect(request, sleep_fn(delay_seconds))
    except ClientDisconnectedError as exc:
        raise ClientDisconnectedError(retries=retries, attempts=attempts) from exc
    if await request.is_disconnected():
        raise ClientDisconnectedError(retries=retries, attempts=attempts)


_CIRCUIT_IGNORED_STATUSES = frozenset({400, 413, 422})


async def execute_with_retry[T](
    *,
    request: Request,
    provider_name: str,
    config: RetryConfig,
    budget: ProviderRetryBudget,
    attempt_fn: Callable[[httpx.Timeout, float], Awaitable[T]],
    is_stream: bool = False,
    emit_total_timeout: bool = True,
    defer_success_outcome: bool = False,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
    on_retry: Callable[[str], None] | None = None,
    on_timeout: Callable[[str], None] | None = None,
    on_budget_exhausted: Callable[[], None] | None = None,
    on_attempt_outcome: Callable[[bool], Awaitable[None]] | None = None,
    on_attempt_ignored: Callable[[], Awaitable[None]] | None = None,
) -> RetryOutcome[T]:
    """Execute `attempt_fn` with total deadline, full-jitter retries, and retry budget."""
    budget.record_request(provider_name)
    start = clock()
    deadline = start + config.total_timeout_seconds
    retries = 0
    attempts = 0
    outcome_settled = False

    async def _release_ignored() -> None:
        if on_attempt_ignored is not None:
            with anyio.CancelScope(shield=True):
                await on_attempt_ignored()

    async def _record_outcome(is_failure: bool) -> None:
        nonlocal outcome_settled
        outcome_settled = True
        if on_attempt_outcome is not None:
            with anyio.CancelScope(shield=True):
                await on_attempt_outcome(is_failure)

    try:
        for attempt in range(config.max_retries + 1):
            if await request.is_disconnected():
                await _release_ignored()
                raise ClientDisconnectedError(retries=retries, attempts=attempts)

            remaining = deadline - clock()
            if remaining <= 0.0:
                await _release_ignored()
                if emit_total_timeout and on_timeout is not None:
                    on_timeout("total")
                err = ProviderError(
                    f"Total request deadline ({config.total_timeout_seconds}s) exceeded",
                    provider=provider_name,
                    status_code=504,
                    retryable=False,
                    timeout_kind="total",
                    error_reason="timeout",
                )
                raise RetryExecutionError(err, retries=retries, attempts=attempts)

            attempt_timeout = build_attempt_timeout(config, remaining, is_stream=is_stream)
            attempts = attempt + 1
            outcome_settled = False
            try:
                value = await _run_cancellable_with_disconnect(
                    request,
                    asyncio.wait_for(attempt_fn(attempt_timeout, remaining), timeout=remaining),
                )
                outcome_settled = True
                if not defer_success_outcome:
                    await _record_outcome(False)
                return RetryOutcome(
                    value=value,
                    retries=retries,
                    upstream_elapsed_s=max(0.0, clock() - start),
                    attempts=attempts,
                )
            except ClientDisconnectedError as exc:
                await _release_ignored()
                raise ClientDisconnectedError(retries=retries, attempts=attempts) from exc
            except TimeoutError as exc:
                await _record_outcome(True)
                # Outer asyncio.wait_for expired on the remaining candidate/total deadline.
                if emit_total_timeout and on_timeout is not None:
                    on_timeout("total")
                total_err = ProviderError(
                    f"Total request deadline ({config.total_timeout_seconds}s) exceeded",
                    provider=provider_name,
                    status_code=504,
                    retryable=False,
                    timeout_kind="total",
                    error_reason="timeout",
                )
                raise RetryExecutionError(total_err, retries=retries, attempts=attempts) from exc
            except ProviderError as exc:
                if exc.status_code in _CIRCUIT_IGNORED_STATUSES:
                    outcome_settled = True
                    await _release_ignored()
                else:
                    await _record_outcome(True)

                remaining_after = deadline - clock()
                t_kind = exc.timeout_kind
                if not is_stream and t_kind == "ttft":
                    # Non-streaming read timeout uses remaining candidate/total deadline.
                    t_kind = "total"
                if t_kind is not None:
                    effective_kind = (
                        "total"
                        if (t_kind == "total" or remaining_after <= 0.0)
                        else t_kind
                    )
                    if (effective_kind != "total" or emit_total_timeout) and on_timeout is not None:
                        on_timeout(effective_kind)
                    if effective_kind == "total":
                        deadline_err = ProviderError(
                            f"Total request deadline ({config.total_timeout_seconds}s) exceeded",
                            provider=provider_name,
                            status_code=504,
                            retryable=False,
                            timeout_kind="total",
                            error_reason="timeout",
                        )
                        raise RetryExecutionError(
                            deadline_err, retries=retries, attempts=attempts
                        ) from exc
                elif exc.retryable and remaining_after <= 0.0:
                    if emit_total_timeout and on_timeout is not None:
                        on_timeout("total")
                    deadline_err = ProviderError(
                        f"Total request deadline ({config.total_timeout_seconds}s) exceeded",
                        provider=provider_name,
                        status_code=504,
                        retryable=False,
                        timeout_kind="total",
                        error_reason="timeout",
                    )
                    raise RetryExecutionError(
                        deadline_err, retries=retries, attempts=attempts
                    ) from exc

                if not exc.retryable or attempt >= config.max_retries:
                    raise RetryExecutionError(exc, retries=retries, attempts=attempts) from exc

                if not budget.try_consume_retry(provider_name):
                    if on_budget_exhausted is not None:
                        on_budget_exhausted()
                    logger.warning(
                        "upstream_retry_budget_exhausted",
                        provider=provider_name,
                        attempt=attempt + 1,
                    )
                    raise RetryExecutionError(exc, retries=retries, attempts=attempts) from exc

                delay = compute_backoff_delay(
                    config=config,
                    retry_index=retries,
                    exc=exc,
                    remaining_deadline=remaining_after,
                    rng=rng,
                )
                if delay is None:
                    if emit_total_timeout and on_timeout is not None:
                        on_timeout("total")
                    deadline_err = ProviderError(
                        f"Total request deadline ({config.total_timeout_seconds}s) exceeded",
                        provider=provider_name,
                        status_code=504,
                        retryable=False,
                        timeout_kind="total",
                        error_reason="timeout",
                    )
                    raise RetryExecutionError(
                        deadline_err, retries=retries, attempts=attempts
                    ) from exc

                retries += 1
                reason = classify_retry_reason(exc)
                if on_retry is not None:
                    on_retry(reason)
                logger.info(
                    "upstream_retry_scheduled",
                    provider=provider_name,
                    retry_attempt=retries,
                    reason=reason,
                    delay_seconds=round(delay, 4),
                )
                if delay > 0.0:
                    await _sleep_with_disconnect(
                        request, delay, sleep_fn, retries=retries, attempts=attempts
                    )

                if deadline - clock() <= 0.0:
                    if emit_total_timeout and on_timeout is not None:
                        on_timeout("total")
                    deadline_err = ProviderError(
                        f"Total request deadline ({config.total_timeout_seconds}s) exceeded",
                        provider=provider_name,
                        status_code=504,
                        retryable=False,
                        timeout_kind="total",
                        error_reason="timeout",
                    )
                    raise RetryExecutionError(
                        deadline_err, retries=retries, attempts=attempts
                    ) from exc
    except asyncio.CancelledError:
        if not outcome_settled:
            await _release_ignored()
        raise

    raise AssertionError("Unreachable retry loop termination")
