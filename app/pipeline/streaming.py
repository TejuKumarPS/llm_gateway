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


class SSEAccumulator:
    """Incrementally parses SSE `data:` lines from raw byte chunks without delaying them."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._line_buffer = ""
        self._content_parts: list[str] = []
        self._usage: dict[str, Any] | None = None
        self._flushed = False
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
                if isinstance(delta, dict) and isinstance(delta.get("content"), str):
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


async def stream_upstream_sse(
    request: Request,
    upstream: UpstreamStream,
    messages_payload: list[dict[str, Any]],
    provider_name: str,
    model_name: str,
    on_complete: Callable[[StreamUsage], Awaitable[None]] | None = None,
) -> AsyncIterator[bytes]:
    """Forward upstream SSE bytes immediately and close upstream on disconnect or completion."""
    accumulator = SSEAccumulator()
    start = time.perf_counter()
    ttfb_ms: float | None = None
    cancelled = False
    stream_error: str | None = None

    try:
        async for chunk in upstream.iter_bytes():
            if await request.is_disconnected():
                cancelled = True
                break
            if not chunk:
                continue
            if ttfb_ms is None:
                ttfb_ms = round((time.perf_counter() - start) * 1000.0, 3)
            accumulator.feed(chunk)
            yield chunk
        else:
            accumulator.flush()
            if not accumulator.saw_done and not await request.is_disconnected():
                stream_error = "missing_done"
                yield _format_sse_error(
                    "Upstream stream ended without [DONE]",
                    code="stream_incomplete",
                )
    except (asyncio.CancelledError, GeneratorExit):
        cancelled = True
        raise
    except ProviderError as exc:
        stream_error = exc.message
        yield _format_sse_error(exc.message, code="stream_interrupted")
    finally:
        usage, _ = accumulator.finalize(messages_payload)
        # Shield cleanup and refund callback so client-disconnect cancellation cannot abort them.
        with anyio.CancelScope(shield=True):
            await upstream.aclose()
            if on_complete is not None:
                try:
                    await on_complete(usage)
                except Exception as exc:
                    logger.warning("stream_completion_callback_failed", error=str(exc))

        duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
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
            ttfb_ms=ttfb_ms,
            duration_ms=duration_ms,
        )
