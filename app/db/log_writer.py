"""Non-blocking bounded-queue async writer for Postgres `request_logs`."""

import asyncio
import contextlib
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import structlog
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import RequestLog

logger = structlog.get_logger(__name__)


class _MonotonicCounter:
    """In-process metric-ready counter."""

    def __init__(self, on_inc: Callable[[int], None] | None = None) -> None:
        self._value = 0
        self._on_inc = on_inc

    @property
    def value(self) -> int:
        """Current counter value."""
        return self._value

    def inc(self, amount: int = 1) -> int:
        """Increment counter by `amount` and return the new total."""
        self._value += amount
        if self._on_inc is not None:
            self._on_inc(amount)
        return self._value

    def reset(self) -> None:
        """Reset counter to zero (primarily for unit tests)."""
        self._value = 0


DroppedLogsCounter = _MonotonicCounter
dropped_logs_counter = _MonotonicCounter()
failed_log_writes_counter = _MonotonicCounter()


def coerce_request_uuid(request_id: str | None) -> uuid.UUID:
    """Convert an `X-Request-Id` string into a UUID (deterministic UUIDv5 for custom strings)."""
    if not request_id:
        return uuid.uuid4()
    try:
        return uuid.UUID(request_id)
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_OID, request_id)


@dataclass(slots=True, frozen=True)
class RequestLogEntry:
    """In-memory log payload enqueued after request completion."""

    id: uuid.UUID
    ts: datetime
    api_key_id: uuid.UUID | None
    requested_model: str
    resolved_provider: str | None
    resolved_model: str | None
    route_reason: str | None
    cache_status: str
    similarity_score: float | None
    status_code: int
    stream: bool
    prompt_tokens: int
    completion_tokens: int
    tokens_estimated: bool
    cost_usd: Decimal
    latency_ms: float
    ttfb_ms: float | None
    retries: int = 0
    fallback_used: bool = False
    attempted_candidates: int | None = None
    error_type: str | None = None

    def to_values(self) -> dict[str, object]:
        """Return a column mapping suitable for Core INSERT or ORM instantiation."""
        return {
            "id": self.id,
            "ts": self.ts,
            "api_key_id": self.api_key_id,
            "requested_model": self.requested_model,
            "resolved_provider": self.resolved_provider,
            "resolved_model": self.resolved_model,
            "route_reason": self.route_reason,
            "cache_status": self.cache_status,
            "similarity_score": self.similarity_score,
            "status_code": self.status_code,
            "stream": self.stream,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens_estimated": self.tokens_estimated,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "ttfb_ms": self.ttfb_ms,
            "retries": self.retries,
            "fallback_used": self.fallback_used,
            "attempted_candidates": self.attempted_candidates,
            "error_type": self.error_type,
        }

    def to_orm(self) -> RequestLog:
        """Convert to a SQLAlchemy `RequestLog` ORM row."""
        return RequestLog(**self.to_values())


class RequestLogWriter:
    """Async background batch writer with bounded queue and graceful shutdown flush.

    Backpressure policy: drop newest entry on `QueueFull` and increment
    `dropped_logs_counter` so request handlers never block.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
        *,
        maxsize: int = 10_000,
        batch_size: int = 100,
        flush_interval: float = 0.25,
        max_write_retries: int = 3,
        retry_backoff_seconds: float = 0.1,
        shutdown_timeout_seconds: float = 10.0,
        clock: Callable[[], float] | None = None,
        dropped_counter: _MonotonicCounter | None = None,
        failed_writes_counter: _MonotonicCounter | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._maxsize = maxsize
        self._buffer: deque[RequestLogEntry] = deque()
        self._batch_size = max(1, batch_size)
        self._flush_interval = max(0.01, flush_interval)
        self._max_write_retries = max(0, max_write_retries)
        self._retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._shutdown_timeout_seconds = max(0.0, shutdown_timeout_seconds)
        self._clock: Callable[[], float] = clock or time.monotonic
        self.dropped_counter = dropped_counter or dropped_logs_counter
        self.failed_writes_counter = failed_writes_counter or failed_log_writes_counter
        self._wakeup: asyncio.Event | None = None
        self._write_lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._in_flight_batch: list[RequestLogEntry] | None = None
        self._in_flight_committed = False
        self._task: asyncio.Task[None] | None = None
        self._closing = False

    def _get_write_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._write_lock is None or self._lock_loop is not loop:
            self._write_lock = asyncio.Lock()
            self._lock_loop = loop
        return self._write_lock

    @property
    def qsize(self) -> int:
        """Approximate number of queued log entries."""
        return len(self._buffer)

    def enqueue(self, entry: RequestLogEntry) -> bool:
        """Enqueue a log entry without blocking; drops newest if the queue is full."""
        if self._closing:
            self.dropped_counter.inc()
            return False
        if self._maxsize > 0 and len(self._buffer) >= self._maxsize:
            self.dropped_counter.inc()
            logger.warning(
                "request_log_queue_full_dropped_newest",
                dropped_total=self.dropped_counter.value,
            )
            return False
        self._buffer.append(entry)
        if self._wakeup is not None:
            self._wakeup.set()
        return True

    def start(self) -> None:
        """Start the background flush worker task if not already running."""
        self._closing = False
        self._get_write_lock()
        if self._task is None or self._task.done():
            self._wakeup = asyncio.Event()
            if self._buffer:
                self._wakeup.set()
            self._task = asyncio.create_task(self._worker_loop())

    async def _write_batch(self, batch: list[RequestLogEntry]) -> None:
        if not batch or self._session_factory is None:
            return
        last_exc: Exception | None = None
        for attempt in range(self._max_write_retries + 1):
            try:
                async with self._session_factory() as session:
                    if isinstance(session, AsyncSession):
                        stmt = (
                            pg_insert(RequestLog)
                            .values([item.to_values() for item in batch])
                            .on_conflict_do_nothing(index_elements=["id"])
                        )
                        await session.execute(stmt)
                    else:
                        session.add_all([item.to_orm() for item in batch])
                    await session.commit()
                    self._in_flight_committed = True
                return
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_write_retries and self._retry_backoff_seconds > 0:
                    await asyncio.sleep(self._retry_backoff_seconds * (2**attempt))

        self.failed_writes_counter.inc(len(batch))
        logger.warning(
            "request_log_batch_dropped_after_retries",
            batch_size=len(batch),
            attempts=self._max_write_retries + 1,
            failed_total=self.failed_writes_counter.value,
            error=str(last_exc),
        )

    def _pop_batch(self) -> list[RequestLogEntry]:
        """Collect up to `batch_size` currently buffered entries."""
        batch: list[RequestLogEntry] = []
        while self._buffer and len(batch) < self._batch_size:
            batch.append(self._buffer.popleft())
        return batch

    async def _write_batch_locked(self, batch: list[RequestLogEntry]) -> None:
        """Persist `batch` under the caller-held write lock; restore to front on cancellation."""
        self._in_flight_batch = batch
        self._in_flight_committed = False
        try:
            await self._write_batch(batch)
        except asyncio.CancelledError:
            if not self._in_flight_committed:
                self._buffer.extendleft(reversed(batch))
            raise
        finally:
            self._in_flight_batch = None
            self._in_flight_committed = False

    async def _worker_loop(self) -> None:
        while True:
            if not self._buffer and not self._closing:
                wakeup = self._wakeup
                if wakeup is not None:
                    wakeup.clear()
                    if not self._buffer and not self._closing:
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(wakeup.wait(), timeout=self._flush_interval)
            if self._buffer:
                async with self._get_write_lock():
                    if self._buffer:
                        batch = self._pop_batch()
                        await self._write_batch_locked(batch)
                continue
            if self._closing:
                break

    async def flush_now(self) -> None:
        """Wait for any in-flight write, then drain and persist all queued entries sequentially."""
        lock = self._get_write_lock()
        while True:
            async with lock:
                if not self._buffer:
                    return
                batch = self._pop_batch()
                await self._write_batch_locked(batch)

    async def stop(self, *, timeout: float | None = None) -> None:
        """Signal shutdown and drain remaining entries within total shutdown timeout."""
        total_timeout = self._shutdown_timeout_seconds if timeout is None else max(0.0, timeout)
        deadline = self._clock() + total_timeout
        self._closing = True
        task = self._task
        wakeup = self._wakeup
        self._task = None
        self._wakeup = None
        if wakeup is not None:
            wakeup.set()
        if task is not None:
            current_loop = asyncio.get_running_loop()
            if task.get_loop() is current_loop:
                if not task.done():
                    remaining = max(0.0, deadline - self._clock())
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
                    except TimeoutError:
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                else:
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            elif not task.done():
                task.get_loop().call_soon_threadsafe(task.cancel)

        if (
            not self._buffer
            and self._in_flight_batch is None
            and not self._get_write_lock().locked()
        ):
            return

        remaining_flush = max(0.0, deadline - self._clock())
        try:
            await asyncio.wait_for(self.flush_now(), timeout=remaining_flush)
        except TimeoutError:
            in_flight_uncommitted = (
                len(self._in_flight_batch)
                if self._in_flight_batch is not None and not self._in_flight_committed
                else 0
            )
            unwritten = len(self._buffer) + in_flight_uncommitted
            self._buffer.clear()
            if unwritten > 0:
                self.failed_writes_counter.inc(unwritten)
            logger.error(
                "request_log_shutdown_flush_timed_out",
                unwritten_rows=unwritten,
                failed_total=self.failed_writes_counter.value,
                timeout_seconds=total_timeout,
            )


def make_log_entry(
    *,
    request_id: str | None,
    api_key_id: uuid.UUID | None,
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
) -> RequestLogEntry:
    """Construct a `RequestLogEntry` stamped with current UTC time."""
    return RequestLogEntry(
        id=coerce_request_uuid(request_id),
        ts=datetime.now(UTC),
        api_key_id=api_key_id,
        requested_model=requested_model,
        resolved_provider=resolved_provider,
        resolved_model=resolved_model,
        route_reason=route_reason,
        cache_status=cache_status,
        similarity_score=similarity_score,
        status_code=status_code,
        stream=stream,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_estimated=tokens_estimated,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        ttfb_ms=ttfb_ms,
        retries=retries,
        fallback_used=fallback_used,
        attempted_candidates=attempted_candidates,
        error_type=error_type,
    )
