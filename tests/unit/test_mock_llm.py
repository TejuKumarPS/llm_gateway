"""Unit tests for the standalone mock LLM server (non-streaming and streaming)."""

import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mock_llm.config import MockSettings
from mock_llm.main import create_app


def _parse_sse_events(raw_text: str) -> list[str]:
    """Extract non-empty `data:` payloads from a raw SSE response body."""
    events: list[str] = []
    for block in raw_text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(line.removeprefix("data: "))
    return events


def test_mock_healthz() -> None:
    client = TestClient(create_app(MockSettings()))
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_non_streaming_chat_completion_shape_and_usage() -> None:
    settings = MockSettings(latency_ms=0, error_rate=0.0, output_tokens=12)
    client = TestClient(create_app(settings))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hello gateway world"},
            ],
            "user": "test-user",
            "custom_extra_field": {"nested": True},
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert isinstance(body["created"], int)
    assert body["model"] == "mock-small"

    assert len(body["choices"]) == 1
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"
    assert len(choice["message"]["content"].split()) == 12
    assert choice["finish_reason"] == "stop"

    usage = body["usage"]
    assert usage["prompt_tokens"] == 5  # "Be brief." (2) + "Hello gateway world" (3)
    assert usage["completion_tokens"] == 12
    assert usage["total_tokens"] == 17


def test_output_length_respects_max_tokens_cap() -> None:
    settings = MockSettings(output_tokens=40)
    client = TestClient(create_app(settings))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 7,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 7
    assert len(body["choices"][0]["message"]["content"].split()) == 7


def test_error_rate_one_always_fails() -> None:
    settings = MockSettings(error_rate=1.0, error_status_code=503)
    client = TestClient(create_app(settings))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["type"] == "server_error"
    assert body["error"]["code"] == "mock_error"


def test_latency_setting_delays_response() -> None:
    settings = MockSettings(latency_ms=60.0)
    client = TestClient(create_app(settings))

    start = time.perf_counter()
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "ping"}],
        },
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert response.status_code == 200
    assert elapsed_ms >= 45.0


def test_settings_load_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_LATENCY_MS", "25")
    monkeypatch.setenv("MOCK_ERROR_RATE", "0.3")
    monkeypatch.setenv("MOCK_ERROR_STATUS_CODE", "502")
    monkeypatch.setenv("MOCK_OUTPUT_TOKENS", "64")

    settings = MockSettings()
    assert settings.latency_ms == 25.0
    assert settings.error_rate == 0.3
    assert settings.error_status_code == 502
    assert settings.output_tokens == 64


def test_streaming_chat_completion_sse_format() -> None:
    settings = MockSettings(output_tokens=10)
    client = TestClient(create_app(settings))

    non_stream = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "Hello streaming world"}],
            "stream": False,
        },
    )
    expected_content = non_stream.json()["choices"][0]["message"]["content"]

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "Hello streaming world"}],
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        raw = "".join(response.iter_text())

    events = _parse_sse_events(raw)
    assert events[-1] == "[DONE]"

    chunks: list[dict[str, Any]] = [json.loads(item) for item in events[:-1]]
    assert len(chunks) == 12  # role chunk + 10 token chunks + finish chunk

    chunk_ids = {c["id"] for c in chunks}
    assert len(chunk_ids) == 1
    assert next(iter(chunk_ids)).startswith("chatcmpl-")
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert all(c["model"] == "mock-small" for c in chunks)
    assert all("usage" not in c for c in chunks)

    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert chunks[-1]["choices"][0]["delta"] == {}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    assembled = "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]
    )
    assert assembled == expected_content


def test_streaming_with_include_usage() -> None:
    settings = MockSettings(output_tokens=6)
    client = TestClient(create_app(settings))

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "one two three"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as response:
        assert response.status_code == 200
        raw = "".join(response.iter_text())

    events = _parse_sse_events(raw)
    assert events[-1] == "[DONE]"

    chunks = [json.loads(item) for item in events[:-1]]
    usage_chunk = chunks[-1]
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 6,
        "total_tokens": 9,
    }


def test_streaming_respects_max_tokens_and_error_rate() -> None:
    cap_client = TestClient(create_app(MockSettings(output_tokens=20)))
    with cap_client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        events = _parse_sse_events("".join(response.iter_text()))

    assert events[-1] == "[DONE]"
    chunks = [json.loads(item) for item in events[:-1]]
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assembled = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert len(assembled.split()) == 4

    err_client = TestClient(create_app(MockSettings(error_rate=1.0, error_status_code=503)))
    err_response = err_client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert err_response.status_code == 503
    assert err_response.json()["error"]["code"] == "mock_error"


def test_streaming_latency_setting_delays_response() -> None:
    client = TestClient(create_app(MockSettings(latency_ms=60.0, output_tokens=3)))
    start = time.perf_counter()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "ping"}],
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        events = _parse_sse_events("".join(response.iter_text()))
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert events[-1] == "[DONE]"
    assert elapsed_ms >= 45.0


def test_streaming_token_delay_ms() -> None:
    tokens = 4
    delay_ms = 25.0
    client = TestClient(create_app(MockSettings(output_tokens=tokens, token_delay_ms=delay_ms)))

    start = time.perf_counter()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "ping"}],
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        events = _parse_sse_events("".join(response.iter_text()))
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert events[-1] == "[DONE]"
    assert elapsed_ms >= tokens * delay_ms * 0.75
