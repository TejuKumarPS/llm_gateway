"""SSE streaming pass-through, incremental usage capture, and disconnect cancellation."""

import asyncio
import codecs
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import anyio
import structlog
from fastapi import Request

from app.core.tokens import count_text_tokens, estimate_messages_tokens
from app.providers.base import ProviderError, UpstreamStream

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class StreamUsage:
    """Token usage summary for a completed or interrupted stream."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tokens_estimated: bool


@dataclass(slots=True)
class StreamOutcome:
    """Final telemetry emitted when an SSE stream completes, errors, or disconnects."""

    usage: StreamUsage
    ttfb_ms: float | None
    duration_ms: float
    finish_reason: str | None
    cancelled: bool
    stream_error: str | None
    stream_error_code: str | None = None
    stream_timeout_kind: str | None = None
    completion_response: dict[str, Any] | None = None


class SSEAccumulator:
    """Incrementally parses SSE `data:` lines from raw byte chunks without delaying them."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._line_buffer = ""
        self._content_parts: list[str] = []
        self._usage: dict[str, Any] | None = None
        self._flushed = False
        self.completion_id: str | None = None
        self.created: int | None = None
        self.model: str | None = None
        self.role: str = "assistant"
        self.finish_reason: str | None = None
        self.saw_done: bool = False

    def _process_line(self, line: str) -> None:
        stripped = line.rstrip("\r")
        if not stripped.startswith("data:"):
            return
        payload_str = stripped[5:].strip()
        if not payload_str:
            return
        if payload_str == "[DONE]":
            self.saw_done = True
            return
        try:
            chunk = json.loads(payload_str)
        except ValueError:
            return
        if not isinstance(chunk, dict):
            return

        if self.completion_id is None and isinstance(chunk.get("id"), str):
            self.completion_id = chunk["id"]
        if self.created is None and isinstance(chunk.get("created"), int):
            self.created = chunk["created"]
        if self.model is None and isinstance(chunk.get("model"), str):
            self.model = chunk["model"]

        usage = chunk.get("usage")
        if isinstance(usage, dict) and (
            "prompt_tokens" in usage or "completion_tokens" in usage
        ):
            self._usage = usage

        choices = chunk.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                if first.get("finish_reason") is not None:
                    self.finish_reason = str(first["finish_reason"])
                delta = first.get("delta")
                if isinstance(delta, dict):
                    if isinstance(delta.get("role"), str):
                        self.role = delta["role"]
                    if isinstance(delta.get("content"), str):
                        self._content_parts.append(delta["content"])

    def feed(self, raw_bytes: bytes) -> None:
        """Decode and inspect complete SSE lines from an incoming byte chunk."""
        if not raw_bytes:
            return
        self._line_buffer += self._decoder.decode(raw_bytes, final=False)
        while "\n" in self._line_buffer:
            line, self._line_buffer = self._line_buffer.split("\n", 1)
            self._process_line(line)

    def flush(self) -> None:
        """Flush any trailing decoded bytes and partial line buffer."""
        if self._flushed:
            return
        self._flushed = True
        tail = self._decoder.decode(b"", final=True)
        if tail:
            self._line_buffer += tail
        if self._line_buffer:
            self._process_line(self._line_buffer)
            self._line_buffer = ""

    def finalize(self, messages_payload: list[dict[str, Any]]) -> tuple[StreamUsage, str]:
        """Flush buffered text and return `(StreamUsage, full_content)`."""
        self.flush()

        content = "".join(self._content_parts)
        if self._usage is not None:
            prompt_tokens = int(self._usage.get("prompt_tokens") or 0)
            completion_tokens = int(self._usage.get("completion_tokens") or 0)
            total_tokens = int(
                self._usage.get("total_tokens") or (prompt_tokens + completion_tokens)
            )
            return (
                StreamUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    tokens_estimated=False,
                ),
                content,
            )

        prompt_tokens = estimate_messages_tokens(messages_payload)
        completion_tokens = count_text_tokens(content)
        return (
            StreamUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                tokens_estimated=True,
            ),
            content,
        )


    def build_completion_response(
        self,
        usage: StreamUsage,
        content: str,
        fallback_model: str,
    ) -> dict[str, Any]:
        """Build an OpenAI `chat.completion` JSON dict from accumulated SSE chunks."""
        return {
            "id": self.completion_id or "chatcmpl-stream",
            "object": "chat.completion",
            "created": self.created if self.created is not None else int(time.time()),
            "model": self.model or fallback_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": self.role, "content": content},
                    "finish_reason": self.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        }


@dataclass(slots=True)
class OpenedUpstreamStream:
    """An open upstream SSE stream after its first client-forwardable chunk arrived."""

    upstream: UpstreamStream
    iterator: AsyncIterator[bytes]
    first_client_bytes: bytes
    event_buffer: bytes
    accumulator: SSEAccumulator
    start_clock: float
    ttfb_ms: float


def _format_sse_error(message: str, code: str) -> bytes:
    """Format an OpenAI-style SSE error frame followed by `data: [DONE]`."""
    error_event = {
        "error": {
            "message": message,
            "type": "upstream_error",
            "code": code,
            "param": None,
        }
    }
    return f"data: {json.dumps(error_event)}\n\ndata: [DONE]\n\n".encode()


def _split_sse_event(buffer: bytes) -> tuple[bytes, bytes] | None:
    """Pop the first complete SSE event (`\\n\\n` or `\\r\\n\\r\\n` terminated) if present."""
    lf_idx = buffer.find(b"\n\n")
    crlf_idx = buffer.find(b"\r\n\r\n")
    if lf_idx == -1 and crlf_idx == -1:
        return None
    if crlf_idx != -1 and (lf_idx == -1 or crlf_idx < lf_idx):
        cut = crlf_idx + 4
        return buffer[:cut], buffer[cut:]
    cut = lf_idx + 2
    return buffer[:cut], buffer[cut:]


def _strip_usage_from_sse_event(event_bytes: bytes) -> bytes | None:
    """Remove gateway-injected usage payloads from an SSE event before client delivery."""
    if b'"usage"' not in event_bytes and b"'usage'" not in event_bytes:
        return event_bytes

    text = event_bytes.decode("utf-8", errors="replace")
    kept_lines: list[str] = []
    modified = False

    for line in text.splitlines():
        stripped = line.rstrip("\r")
        if not stripped.startswith("data:"):
            kept_lines.append(stripped)
            continue
        payload_str = stripped[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            kept_lines.append(stripped)
            continue
        try:
            parsed = json.loads(payload_str)
        except ValueError:
            kept_lines.append(stripped)
            continue

        if isinstance(parsed, dict) and "usage" in parsed:
            modified = True
            choices = parsed.get("choices")
            if not choices:
                # Drop pure usage-only chunk injected by include_usage=True.
                continue
            parsed.pop("usage", None)
            kept_lines.append(f"data: {json.dumps(parsed)}")
        else:
            kept_lines.append(stripped)

    if not modified:
        return event_bytes
    if not kept_lines:
        return None
    return ("\n".join(kept_lines) + "\n\n").encode("utf-8")


async def open_stream_with_first_chunk(
    upstream: UpstreamStream,
    *,
    provider_name: str,
    ttft_timeout_seconds: float,
    total_remaining_seconds: float,
    strip_usage_chunk: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> "OpenedUpstreamStream":
    """Await the first forwardable SSE chunk within TTFT/total deadline, else close & raise."""
    start_clock = clock()
    deadline = start_clock + total_remaining_seconds
    accumulator = SSEAccumulator()
    event_buffer = b""
    upstream_iter = upstream.iter_bytes().__aiter__()

    try:
        while True:
            rem_total = deadline - clock()
            if rem_total <= 0.0:
                raise ProviderError(
                    f"Upstream provider '{provider_name}' exceeded total deadline",
                    provider=provider_name,
                    status_code=504,
                    retryable=False,
                    timeout_kind="total",
                    error_reason="timeout",
                )
            read_budget = min(ttft_timeout_seconds, rem_total)
            try:
                chunk = await asyncio.wait_for(upstream_iter.__anext__(), timeout=read_budget)
            except TimeoutError as exc:
                rem_after = deadline - clock()
                t_kind = (
                    "total"
                    if (rem_after <= 0.0 or rem_total <= ttft_timeout_seconds)
                    else "ttft"
                )
                raise ProviderError(
                    f"Upstream provider '{provider_name}' timed out waiting for first chunk",
                    provider=provider_name,
                    status_code=504,
                    retryable=(t_kind == "ttft"),
                    timeout_kind=t_kind,
                    error_reason="timeout",
                ) from exc
            except StopAsyncIteration as exc:
                if strip_usage_chunk and event_buffer:
                    accumulator.feed(event_buffer)
                    filtered_tail = _strip_usage_from_sse_event(event_buffer)
                    event_buffer = b""
                    if filtered_tail:
                        ttfb_ms = round(max(0.0, clock() - start_clock) * 1000.0, 3)
                        return OpenedUpstreamStream(
                            upstream=upstream,
                            iterator=upstream_iter,
                            first_client_bytes=filtered_tail,
                            event_buffer=event_buffer,
                            accumulator=accumulator,
                            start_clock=start_clock,
                            ttfb_ms=ttfb_ms,
                        )
                raise ProviderError(
                    f"Upstream stream from '{provider_name}' closed before first byte",
                    provider=provider_name,
                    status_code=502,
                    retryable=True,
                    error_reason="connect_error",
                ) from exc

            if not chunk:
                continue

            if not strip_usage_chunk:
                accumulator.feed(chunk)
                ttfb_ms = round(max(0.0, clock() - start_clock) * 1000.0, 3)
                return OpenedUpstreamStream(
                    upstream=upstream,
                    iterator=upstream_iter,
                    first_client_bytes=chunk,
                    event_buffer=event_buffer,
                    accumulator=accumulator,
                    start_clock=start_clock,
                    ttfb_ms=ttfb_ms,
                )

            event_buffer += chunk
            while (split := _split_sse_event(event_buffer)) is not None:
                event_bytes, event_buffer = split
                accumulator.feed(event_bytes)
                filtered = _strip_usage_from_sse_event(event_bytes)
                if filtered:
                    ttfb_ms = round(max(0.0, clock() - start_clock) * 1000.0, 3)
                    return OpenedUpstreamStream(
                        upstream=upstream,
                        iterator=upstream_iter,
                        first_client_bytes=filtered,
                        event_buffer=event_buffer,
                        accumulator=accumulator,
                        start_clock=start_clock,
                        ttfb_ms=ttfb_ms,
                    )
    except BaseException:
        with anyio.CancelScope(shield=True):
            await upstream.aclose()
        raise


async def stream_upstream_sse(
    request: Request,
    upstream: UpstreamStream | OpenedUpstreamStream,
    messages_payload: list[dict[str, Any]],
    provider_name: str,
    model_name: str,
    on_complete: Callable[[StreamOutcome], Awaitable[None]] | None = None,
    *,
    strip_usage_chunk: bool = False,
    idle_timeout_seconds: float | None = None,
    deadline_monotonic: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> AsyncIterator[bytes]:
    """Forward upstream SSE bytes immediately and close upstream on disconnect or completion."""
    if isinstance(upstream, OpenedUpstreamStream):
        raw_upstream = upstream.upstream
        upstream_iter = upstream.iterator
        accumulator = upstream.accumulator
        event_buffer = upstream.event_buffer
        start = upstream.start_clock
        ttfb_ms: float | None = upstream.ttfb_ms
        pending_first: bytes | None = upstream.first_client_bytes
    else:
        raw_upstream = upstream
        upstream_iter = raw_upstream.iter_bytes().__aiter__()
        accumulator = SSEAccumulator()
        event_buffer = b""
        start = clock()
        ttfb_ms = None
        pending_first = None

    cancelled = False
    stream_error: str | None = None
    stream_error_code: str | None = None
    stream_timeout_kind: str | None = None

    async def _next_chunk() -> bytes:
        rem_total: float | None = None
        read_timeout: float | None = idle_timeout_seconds
        if deadline_monotonic is not None:
            rem_total = deadline_monotonic - clock()
            if rem_total <= 0.0:
                raise ProviderError(
                    f"Upstream stream from '{provider_name}' exceeded total request deadline",
                    provider=provider_name,
                    status_code=504,
                    retryable=False,
                    timeout_kind="total",
                    error_reason="timeout",
                )
            read_timeout = (
                min(idle_timeout_seconds, rem_total)
                if idle_timeout_seconds is not None
                else rem_total
            )
        if read_timeout is None:
            return await upstream_iter.__anext__()
        try:
            return await asyncio.wait_for(upstream_iter.__anext__(), timeout=read_timeout)
        except TimeoutError as exc:
            is_total = (
                deadline_monotonic is not None
                and rem_total is not None
                and (
                    (deadline_monotonic - clock()) <= 0.0
                    or (idle_timeout_seconds is not None and rem_total <= idle_timeout_seconds)
                    or idle_timeout_seconds is None
                )
            )
            t_kind = "total" if is_total else "idle"
            msg = (
                f"Upstream stream from '{provider_name}' exceeded total deadline"
                if t_kind == "total"
                else f"Upstream stream from '{provider_name}' idle timeout after "
                f"{idle_timeout_seconds}s"
            )
            raise ProviderError(
                msg,
                provider=provider_name,
                status_code=504,
                retryable=False,
                timeout_kind=t_kind,
                error_reason="timeout",
            ) from exc

    try:
        if pending_first is not None:
            if await request.is_disconnected():
                cancelled = True
            else:
                yield pending_first
                pending_first = None

        if not cancelled:
            while True:
                if await request.is_disconnected():
                    cancelled = True
                    break
                try:
                    chunk = await _next_chunk()
                except StopAsyncIteration:
                    break
                if await request.is_disconnected():
                    cancelled = True
                    break
                if not chunk:
                    continue

                if not strip_usage_chunk:
                    if ttfb_ms is None:
                        ttfb_ms = round(max(0.0, clock() - start) * 1000.0, 3)
                    accumulator.feed(chunk)
                    yield chunk
                    continue

                event_buffer += chunk
                while (split := _split_sse_event(event_buffer)) is not None:
                    event_bytes, event_buffer = split
                    accumulator.feed(event_bytes)
                    filtered = _strip_usage_from_sse_event(event_bytes)
                    if filtered:
                        if ttfb_ms is None:
                            ttfb_ms = round(max(0.0, clock() - start) * 1000.0, 3)
                        yield filtered
            if not cancelled:
                if strip_usage_chunk and event_buffer:
                    accumulator.feed(event_buffer)
                    filtered_tail = _strip_usage_from_sse_event(event_buffer)
                    event_buffer = b""
                    if filtered_tail:
                        if ttfb_ms is None:
                            ttfb_ms = round(max(0.0, clock() - start) * 1000.0, 3)
                        yield filtered_tail

                accumulator.flush()
                if not accumulator.saw_done and not await request.is_disconnected():
                    stream_error = "missing_done"
                    stream_error_code = "missing_done"
                    yield _format_sse_error(
                        "Upstream stream ended without [DONE]",
                        code="stream_incomplete",
                    )
    except (asyncio.CancelledError, GeneratorExit):
        cancelled = True
        raise
    except ProviderError as exc:
        stream_error = exc.message
        stream_timeout_kind = exc.timeout_kind
        stream_error_code = "gateway_timeout" if exc.status_code == 504 else "stream_interrupted"
        yield _format_sse_error(exc.message, code="stream_interrupted")
    finally:
        usage, content = accumulator.finalize(messages_payload)
        duration_ms = round(max(0.0, clock() - start) * 1000.0, 3)
        completion_response: dict[str, Any] | None = None
        if (
            not cancelled
            and stream_error is None
            and accumulator.saw_done
            and accumulator.finish_reason in {"stop", "length"}
        ):
            completion_response = accumulator.build_completion_response(
                usage, content, model_name
            )
        outcome = StreamOutcome(
            usage=usage,
            ttfb_ms=ttfb_ms,
            duration_ms=duration_ms,
            finish_reason=accumulator.finish_reason,
            cancelled=cancelled,
            stream_error=stream_error,
            stream_error_code=stream_error_code,
            stream_timeout_kind=stream_timeout_kind,
            completion_response=completion_response,
        )
        # Shield cleanup and completion callbacks so client disconnects still refund & log.
        with anyio.CancelScope(shield=True):
            await raw_upstream.aclose()
            if on_complete is not None:
                try:
                    await on_complete(outcome)
                except Exception as exc:
                    logger.warning("stream_completion_callback_failed", error=str(exc))

        logger.info(
            "stream_completed",
            provider=provider_name,
            model=model_name,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            tokens_estimated=usage.tokens_estimated,
            finish_reason=accumulator.finish_reason,
            cancelled=cancelled,
            stream_error=stream_error,
            stream_timeout_kind=stream_timeout_kind,
            ttfb_ms=ttfb_ms,
            duration_ms=duration_ms,
        )
