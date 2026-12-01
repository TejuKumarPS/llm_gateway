"""Unit tests for the standalone mock LLM server (non-streaming)."""

import time

import pytest
from fastapi.testclient import TestClient

from mock_llm.config import MockSettings
from mock_llm.main import create_app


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


def test_stream_true_not_yet_implemented() -> None:
    client = TestClient(create_app(MockSettings()))
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-small",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 501
