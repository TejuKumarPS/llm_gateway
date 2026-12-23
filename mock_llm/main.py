"""Mock OpenAI-compatible LLM server for repeatable testing and benchmarking."""

import asyncio
import json
import random
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from mock_llm.config import MockSettings

_VOCAB = (
    "mock",
    "response",
    "token",
    "gateway",
    "test",
    "completion",
    "fast",
    "reliable",
)


class ChatMessage(BaseModel):
    """Single chat message in an OpenAI-compatible request."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    """Subset of OpenAI chat completion request fields; extra fields are allowed."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    stream: bool = False
    stream_options: dict[str, Any] | None = None


def _estimate_prompt_tokens(messages: list[ChatMessage]) -> int:
    """Estimate prompt token count deterministically from message text."""
    total = 0
    for msg in messages:
        if isinstance(msg.content, str):
            total += len(msg.content.split())
        elif isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"].split())
    return max(1, total)


def _build_completion_tokens(token_count: int) -> list[str]:
    """Generate deterministic mock tokens."""
    vocab_len = len(_VOCAB)
    return [_VOCAB[i % vocab_len] for i in range(token_count)]


def _plan_completion(
    payload: ChatCompletionRequest, cfg: MockSettings
) -> tuple[str, int, int, list[str], str]:
    """Compute ID, timestamp, token counts, tokens, and finish_reason for a request."""
    if payload.max_tokens is not None and payload.max_tokens < cfg.output_tokens:
        completion_tokens = payload.max_tokens
        finish_reason = "length"
    else:
        completion_tokens = cfg.output_tokens
        finish_reason = "stop"

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    prompt_tokens = _estimate_prompt_tokens(payload.messages)
    tokens = _build_completion_tokens(completion_tokens)
    return completion_id, created, prompt_tokens, tokens, finish_reason


def _format_sse(data: dict[str, Any]) -> str:
    """Serialize a chunk dictionary as a Server-Sent Events frame."""
    return f"data: {json.dumps(data)}\n\n"


def _make_chunk(
    completion_id: str,
    created: int,
    model: str,
    choices: list[dict[str, Any]],
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat.completion.chunk payload."""
    chunk: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


async def _stream_completion(
    completion_id: str,
    created: int,
    model: str,
    prompt_tokens: int,
    tokens: list[str],
    finish_reason: str,
    include_usage: bool,
    token_delay_ms: float = 0.0,
) -> AsyncIterator[str]:
    """Yield OpenAI SSE chunks followed by `data: [DONE]`."""
    yield _format_sse(
        _make_chunk(
            completion_id,
            created,
            model,
            [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        )
    )

    for idx, token in enumerate(tokens):
        if token_delay_ms > 0:
            await asyncio.sleep(token_delay_ms / 1000.0)
        piece = token if idx == 0 else f" {token}"
        yield _format_sse(
            _make_chunk(
                completion_id,
                created,
                model,
                [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            )
        )

    yield _format_sse(
        _make_chunk(
            completion_id,
            created,
            model,
            [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        )
    )

    if include_usage:
        completion_tokens = len(tokens)
        yield _format_sse(
            _make_chunk(
                completion_id,
                created,
                model,
                [],
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            )
        )

    yield "data: [DONE]\n\n"


def _parse_error_sequence(raw: str | None, default_status: int) -> list[int | str | None]:
    """Parse comma-separated `MOCK_ERROR_SEQUENCE` tokens into HTTP codes, 'hang', or None."""
    if not raw or not raw.strip():
        return []
    steps: list[int | str | None] = []
    for token in raw.split(","):
        cleaned = token.strip().lower()
        if not cleaned:
            continue
        if cleaned in {"ok", "200"}:
            steps.append(None)
        elif cleaned == "fail":
            steps.append(default_status)
        elif cleaned == "hang":
            steps.append("hang")
        else:
            code = int(cleaned)
            if 400 <= code <= 599:
                steps.append(code)
            else:
                raise ValueError(f"Unsupported MOCK_ERROR_SEQUENCE status: {token!r}")
    return steps


def create_app(settings: MockSettings | None = None) -> FastAPI:
    """Create the mock LLM FastAPI application."""
    app = FastAPI(title="Mock LLM Server", version="0.1.0")
    cfg_resolved = settings or MockSettings()
    app.state.settings = cfg_resolved
    app.state.error_sequence = _parse_error_sequence(
        cfg_resolved.error_sequence, cfg_resolved.error_status_code
    )
    app.state.error_sequence_idx = 0

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        payload: ChatCompletionRequest, request: Request
    ) -> Response:
        cfg: MockSettings = request.app.state.settings

        if cfg.latency_ms > 0:
            await asyncio.sleep(cfg.latency_ms / 1000.0)

        seq: list[int | str | None] = request.app.state.error_sequence
        injected_status: int | None = None
        should_hang = False
        if seq:
            idx = request.app.state.error_sequence_idx
            request.app.state.error_sequence_idx = idx + 1
            step = seq[idx % len(seq)]
            if step == "hang":
                should_hang = True
            elif isinstance(step, int):
                injected_status = step
        else:
            if cfg.hang_seconds > 0:
                should_hang = True
            elif cfg.error_rate > 0 and (
                cfg.error_rate >= 1.0 or random.random() < cfg.error_rate
            ):
                injected_status = cfg.error_status_code

        if should_hang:
            hang_delay = cfg.hang_seconds if cfg.hang_seconds > 0 else 5.0
            await asyncio.sleep(hang_delay)

        if injected_status is not None:
            return JSONResponse(
                status_code=injected_status,
                content={
                    "error": {
                        "message": "Injected mock upstream error",
                        "type": "server_error",
                        "code": "mock_error",
                        "param": None,
                    }
                },
            )

        completion_id, created, prompt_tokens, tokens, finish_reason = _plan_completion(
            payload, cfg
        )

        if payload.stream:
            include_usage = bool((payload.stream_options or {}).get("include_usage", False))
            return StreamingResponse(
                _stream_completion(
                    completion_id=completion_id,
                    created=created,
                    model=payload.model,
                    prompt_tokens=prompt_tokens,
                    tokens=tokens,
                    finish_reason=finish_reason,
                    include_usage=include_usage,
                    token_delay_ms=cfg.token_delay_ms,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )

        completion_tokens = len(tokens)
        return JSONResponse(
            status_code=200,
            content={
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": payload.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": " ".join(tokens),
                        },
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )

    return app


app = create_app()
