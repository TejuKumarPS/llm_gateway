"""Mock OpenAI-compatible LLM server for repeatable testing and benchmarking."""

import asyncio
import random
import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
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


def _build_completion_text(token_count: int) -> str:
    """Generate deterministic mock text with `token_count` whitespace-delimited tokens."""
    vocab_len = len(_VOCAB)
    return " ".join(_VOCAB[i % vocab_len] for i in range(token_count))


def create_app(settings: MockSettings | None = None) -> FastAPI:
    """Create the mock LLM FastAPI application."""
    app = FastAPI(title="Mock LLM Server", version="0.1.0")
    app.state.settings = settings or MockSettings()

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        payload: ChatCompletionRequest, request: Request
    ) -> JSONResponse:
        cfg: MockSettings = request.app.state.settings

        if payload.stream:
            return JSONResponse(
                status_code=501,
                content={
                    "error": {
                        "message": "Streaming is not implemented yet",
                        "type": "server_error",
                        "code": "not_implemented",
                        "param": "stream",
                    }
                },
            )

        if cfg.latency_ms > 0:
            await asyncio.sleep(cfg.latency_ms / 1000.0)

        if cfg.error_rate > 0 and (cfg.error_rate >= 1.0 or random.random() < cfg.error_rate):
            return JSONResponse(
                status_code=cfg.error_status_code,
                content={
                    "error": {
                        "message": "Injected mock upstream error",
                        "type": "server_error",
                        "code": "mock_error",
                        "param": None,
                    }
                },
            )

        if payload.max_tokens is not None and payload.max_tokens < cfg.output_tokens:
            completion_tokens = payload.max_tokens
            finish_reason = "length"
        else:
            completion_tokens = cfg.output_tokens
            finish_reason = "stop"

        prompt_tokens = _estimate_prompt_tokens(payload.messages)
        content = _build_completion_text(completion_tokens)

        return JSONResponse(
            status_code=200,
            content={
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": payload.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content,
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
