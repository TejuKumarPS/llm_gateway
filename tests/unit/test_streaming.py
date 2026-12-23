"""Unit tests for SSE streaming pass-through, disconnect cancellation, and usage capture."""

import asyncio
import io
import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import AliasConfig, CandidateConfig, ModelsConfig, ProviderConfig, Settings
from app.db.log_writer import RequestLogWriter
from app.main import create_app
from app.pipeline.streaming import SSEAccumulator
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


def _make_gateway_app(http_client: httpx.AsyncClient) -> FastAPI:
    app = create_app(
        Settings(_env_file=None),
        http_client=http_client,
        log_writer=RequestLogWriter(None),
    )
    key = AuthenticatedKey(
        id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
        name="test-key",
        key_prefix="gw_live_test",
        rpm_limit=0,  # Unlimited in streaming unit tests to avoid Redis dependency
        tpm_limit=0,
        daily_budget_usd=None,
        cache_namespace="test",
        is_active=True,
    )
    app.dependency_overrides[require_api_key] = lambda: key
    return app


def _capture_json_logs() -> io.StringIO:
    stream = io.StringIO()
    root = logging.getLogger()
    if root.handlers:
        root.handlers[0].setStream(stream)
    return stream


def _parse_json_logs(stream: io.StringIO) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for line in stream.getvalue().splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries


def _parse_sse_events(raw_text: str) -> list[str]:
    events: list[str] = []
    for block in raw_text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(line.removeprefix("data: "))
    return events


def _make_asgi_scope(body: bytes) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }


async def test_streaming_pass_through_against_mock_llm() -> None:
    mock_app = create_mock_app(MockSettings(output_tokens=6))
    shared_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    gateway_app = _make_gateway_app(shared_client)
    log_stream = _capture_json_logs()

    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway_app),
                base_url="http://gateway.test",
            ) as client,
            client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hello stream"}],
                    "stream": True,
                },
            ) as resp,
        ):
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            assert resp.headers.get("X-GW-Provider") == "mock"
            assert resp.headers.get("X-GW-Model") == "mock-small"
            assert resp.headers.get("X-Request-Id")
            raw = (await resp.aread()).decode()

        events = _parse_sse_events(raw)
        assert events[-1] == "[DONE]"
        chunks = [json.loads(item) for item in events[:-1]]
        assert all("error" not in c for c in chunks)
        assembled = "".join(
            c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]
        )
        assert len(assembled.split()) == 6

        stream_logs = [
            entry
            for entry in _parse_json_logs(log_stream)
            if entry.get("event") == "stream_completed"
        ]
        assert len(stream_logs) == 1
        assert stream_logs[0]["stream_error"] is None
    finally:
        await shared_client.aclose()


async def test_streaming_forwards_chunks_immediately_without_buffering() -> None:
    gate = asyncio.Event()

    class GatedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"first"},'
                b'"finish_reason":null}]}\n\n'
            )
            await asyncio.wait_for(gate.wait(), timeout=2.0)
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":" second"},'
                b'"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=GatedStream(),
        )

    shared_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gateway_app = _make_gateway_app(shared_client)

    body = json.dumps(
        {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    ).encode()
    receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await receive_queue.put({"type": "http.request", "body": body, "more_body": False})
    send_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        return await receive_queue.get()

    async def send(message: dict[str, Any]) -> None:
        await send_queue.put(message)

    app_task = asyncio.create_task(gateway_app(_make_asgi_scope(body), receive, send))
    try:
        start_msg = await asyncio.wait_for(send_queue.get(), timeout=2.0)
        assert start_msg["type"] == "http.response.start"
        assert start_msg["status"] == 200

        # First chunk must arrive while upstream is still blocked on `gate`.
        first_body = await asyncio.wait_for(send_queue.get(), timeout=2.0)
        assert first_body["type"] == "http.response.body"
        assert b"first" in first_body["body"]
        assert first_body.get("more_body", True) is True

        # Unblock second chunk and collect remaining frames.
        gate.set()
        collected = [first_body["body"]]
        while True:
            msg = await asyncio.wait_for(send_queue.get(), timeout=2.0)
            collected.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break

        await asyncio.wait_for(app_task, timeout=2.0)
        full = b"".join(collected)
        assert b"second" in full
        assert b"data: [DONE]" in full
    finally:
        await receive_queue.put({"type": "http.disconnect"})
        if not app_task.done():
            app_task.cancel()
        await shared_client.aclose()


async def test_client_disconnect_cancels_upstream_stream() -> None:
    upstream_closed = asyncio.Event()
    chunks_sent = 0

    class InfiniteSlowStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal chunks_sent
            for idx in range(100):
                chunks_sent += 1
                yield (
                    f'data: {{"id":"c1","object":"chat.completion.chunk","created":1,'
                    f'"model":"mock-small","choices":[{{"index":0,"delta":{{"content":"t{idx}"}},'
                    f'"finish_reason":null}}]}}\n\n'.encode()
                )
                await asyncio.sleep(0.05)

        async def aclose(self) -> None:
            upstream_closed.set()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=InfiniteSlowStream(),
        )

    shared_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gateway_app = _make_gateway_app(shared_client)
    log_stream = _capture_json_logs()

    body = json.dumps(
        {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    ).encode()
    receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await receive_queue.put({"type": "http.request", "body": body, "more_body": False})
    send_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def receive() -> dict[str, Any]:
        return await receive_queue.get()

    async def send(message: dict[str, Any]) -> None:
        await send_queue.put(message)

    app_task = asyncio.create_task(gateway_app(_make_asgi_scope(body), receive, send))
    try:
        start_msg = await asyncio.wait_for(send_queue.get(), timeout=2.0)
        assert start_msg["status"] == 200
        first_body = await asyncio.wait_for(send_queue.get(), timeout=2.0)
        assert b"t0" in first_body["body"]

        # Signal ASGI client disconnect mid-stream.
        await receive_queue.put({"type": "http.disconnect"})
        await asyncio.wait_for(upstream_closed.wait(), timeout=2.0)
        await asyncio.wait_for(app_task, timeout=2.0)

        assert upstream_closed.is_set()
        assert chunks_sent < 10

        emitted = bytearray()
        while not send_queue.empty():
            msg = send_queue.get_nowait()
            emitted.extend(msg.get("body", b""))
        assert b"stream_incomplete" not in emitted
        assert b"stream_interrupted" not in emitted
        assert b"[DONE]" not in emitted

        stream_logs = [
            entry
            for entry in _parse_json_logs(log_stream)
            if entry.get("event") == "stream_completed"
        ]
        assert len(stream_logs) == 1
        assert stream_logs[0]["cancelled"] is True
        assert stream_logs[0]["stream_error"] is None
    finally:
        if not app_task.done():
            app_task.cancel()
        await shared_client.aclose()


async def test_streaming_captures_usage_when_present_and_estimates_when_absent() -> None:
    mock_app = create_mock_app(MockSettings(output_tokens=5))
    shared_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    gateway_app = _make_gateway_app(shared_client)

    # Second gateway with supports_stream_usage=False to verify estimation fallback
    no_usage_models = ModelsConfig(
        providers={"mock": ProviderConfig(supports_stream_usage=False)},
        aliases={
            "fast": AliasConfig(
                candidates=[CandidateConfig(provider="mock", model="mock-small")]
            )
        },
    )
    gateway_no_inject = create_app(
        Settings(_env_file=None),
        models_config=no_usage_models,
        http_client=shared_client,
        log_writer=RequestLogWriter(None),
    )
    gateway_no_inject.dependency_overrides[require_api_key] = gateway_app.dependency_overrides[
        require_api_key
    ]
    log_stream = _capture_json_logs()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway_app),
            base_url="http://gateway.test",
        ) as client:
            # 1. With include_usage=True -> exact usage captured AND delivered to client
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "one two three"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as resp_with_usage:
                assert resp_with_usage.status_code == 200
                body_with_usage = (await resp_with_usage.aread()).decode()
            assert '"usage"' in body_with_usage

            # 2. Without include_usage on mock (supports_stream_usage=True) ->
            #    injected upstream for exact usage, stripped before client sees it
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "one two three"}],
                    "stream": True,
                },
            ) as resp_injected:
                assert resp_injected.status_code == 200
                body_stripped = (await resp_injected.aread()).decode()
            assert '"usage"' not in body_stripped

        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway_no_inject),
                base_url="http://gateway.test",
            ) as client_no_inject,
            client_no_inject.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "one two three"}],
                    "stream": True,
                },
            ) as resp_est,
        ):
            # 3. Without include_usage on provider with supports_stream_usage=False -> estimated
            assert resp_est.status_code == 200
            await resp_est.aread()

        stream_logs = [
            entry
            for entry in _parse_json_logs(log_stream)
            if entry.get("event") == "stream_completed"
        ]
        assert len(stream_logs) == 3

        exact_client_log, injected_log, est_log = stream_logs
        assert exact_client_log["tokens_estimated"] is False
        assert exact_client_log["prompt_tokens"] == 3
        assert exact_client_log["completion_tokens"] == 5
        assert exact_client_log["total_tokens"] == 8

        assert injected_log["tokens_estimated"] is False
        assert injected_log["prompt_tokens"] == 3
        assert injected_log["completion_tokens"] == 5
        assert injected_log["total_tokens"] == 8

        assert est_log["tokens_estimated"] is True
        assert est_log["prompt_tokens"] > 0
        assert est_log["completion_tokens"] > 0
        assert est_log["total_tokens"] == est_log["prompt_tokens"] + est_log["completion_tokens"]
    finally:
        await shared_client.aclose()


async def test_streaming_pre_stream_and_mid_stream_errors() -> None:
    # 1. Pre-stream upstream 500 -> returns HTTP 502 JSON, not SSE
    mock_err_app = create_mock_app(MockSettings(error_rate=1.0))
    err_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_err_app))
    gateway_err_app = _make_gateway_app(err_client)
    try:
        with TestClient(gateway_err_app) as client:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
        assert resp.status_code == 502
        assert resp.json()["error"]["type"] == "upstream_error"
    finally:
        await err_client.aclose()

    # 2. Mid-stream network failure -> emits SSE error event + [DONE] and closes upstream
    closed = False

    class FailingMidStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"part"},'
                b'"finish_reason":null}]}\n\n'
            )
            raise httpx.ReadError("connection reset mid-stream")

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    def mid_fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=FailingMidStream(),
        )

    mid_client = httpx.AsyncClient(transport=httpx.MockTransport(mid_fail_handler))
    gateway_mid_app = _make_gateway_app(mid_client)
    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway_mid_app),
                base_url="http://gateway.test",
            ) as client,
            client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as resp,
        ):
            assert resp.status_code == 200
            raw = (await resp.aread()).decode()

        events = _parse_sse_events(raw)
        assert events[-1] == "[DONE]"
        assert json.loads(events[0])["choices"][0]["delta"]["content"] == "part"
        err_event = json.loads(events[1])
        assert err_event["error"]["code"] == "stream_interrupted"
        assert closed is True
    finally:
        await mid_client.aclose()


async def test_upstream_ends_without_done_emits_stream_incomplete() -> None:
    class TruncatedCleanStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"partial"},'
                b'"finish_reason":null}]}\n\n'
            )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=TruncatedCleanStream(),
        )

    shared_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gateway_app = _make_gateway_app(shared_client)
    log_stream = _capture_json_logs()

    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway_app),
                base_url="http://gateway.test",
            ) as client,
            client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as resp,
        ):
            assert resp.status_code == 200
            raw = (await resp.aread()).decode()

        events = _parse_sse_events(raw)
        assert len(events) == 3
        assert json.loads(events[0])["choices"][0]["delta"]["content"] == "partial"
        err_event = json.loads(events[1])
        assert err_event["error"]["type"] == "upstream_error"
        assert err_event["error"]["code"] == "stream_incomplete"
        assert events[2] == "[DONE]"

        stream_logs = [
            entry
            for entry in _parse_json_logs(log_stream)
            if entry.get("event") == "stream_completed"
        ]
        assert len(stream_logs) == 1
        assert stream_logs[0]["stream_error"] == "missing_done"
        assert stream_logs[0]["cancelled"] is False
    finally:
        await shared_client.aclose()


def test_sse_accumulator_handles_split_chunks_and_utf8() -> None:
    acc = SSEAccumulator()
    usage_line = (
        'data: {"choices":[],'
        '"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}\n\n'
    )
    frame = (
        'data: {"choices":[{"delta":{"content":"hi 🚀"},"finish_reason":null}]}\n\n'
        + usage_line
        + "data: [DONE]\n\n"
    ).encode()

    # Feed 3 bytes at a time to split JSON lines and multi-byte UTF-8 emojis.
    for i in range(0, len(frame), 3):
        acc.feed(frame[i : i + 3])

    usage, content = acc.finalize([{"role": "user", "content": "test"}])
    assert content == "hi 🚀"
    assert usage.tokens_estimated is False
    assert usage.prompt_tokens == 4
    assert usage.completion_tokens == 2
    assert usage.total_tokens == 6
