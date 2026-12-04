"""Unit tests for S14 exact-match caching, eligibility, isolation, SSE replay, and fail-open."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import Settings
from app.core.redis_backoff import RedisBackoff
from app.db.log_writer import RequestLogWriter
from app.db.models import RequestLog
from app.main import create_app
from app.pipeline.cache import (
    ExactCache,
    build_exact_cache_hash,
    evaluate_request_eligibility,
    exact_cache_redis_key,
    is_response_cacheable,
)
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app
from tests.unit.test_ratelimit import _InMemoryBucketRedis


class _InMemoryExactCacheRedis(_InMemoryBucketRedis):
    """Extends the rate-limit test double with exact-cache string keys and ZSET LRU."""

    def __init__(self, *, now_ms: int = 1_700_000_000_000) -> None:
        super().__init__(now_ms=now_ms)
        self.kv: dict[str, tuple[str, int]] = {}
        self.zsets: dict[str, dict[str, int]] = {}

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        if "ZPOPMIN" in script:
            key, lru_key = str(args[0]), str(args[1])
            member, serialized, ttl, max_entries = (
                str(args[2]),
                str(args[3]),
                int(args[4]),
                int(args[5]),
            )
            self.kv[key] = (serialized, ttl)
            z = self.zsets.setdefault(lru_key, {})
            z[member] = self.now_ms
            self.now_ms += 1
            if max_entries > 0 and len(z) > max_entries:
                excess = len(z) - max_entries
                oldest = sorted(z.items(), key=lambda kv: kv[1])[:excess]
                for m, _ in oldest:
                    del z[m]
                    self.kv.pop(exact_cache_redis_key(m), None)
            return 1

        if "ZREM" in script:
            key, lru_key, member = str(args[0]), str(args[1]), str(args[2])
            entry = self.kv.get(key)
            z = self.zsets.setdefault(lru_key, {})
            if entry is None:
                z.pop(member, None)
                return None
            z[member] = self.now_ms
            self.now_ms += 1
            return entry[0]

        return await super().eval(script, numkeys, *args)


def _key(uid: str, namespace: str, *, rpm: int = 100, tpm: int = 100_000) -> AuthenticatedKey:
    return AuthenticatedKey(
        id=uuid.UUID(uid),
        name=f"key-{namespace}",
        key_prefix="gw_live_cache",
        rpm_limit=rpm,
        tpm_limit=tpm,
        daily_budget_usd=None,
        cache_namespace=namespace,
        is_active=True,
    )


def test_canonical_cache_key_hashes_params_and_hides_plaintext() -> None:
    msgs = [{"role": "user", "content": "  Explain caching cleanly  "}]
    base = {
        "model": "fast",
        "messages": msgs,
        "temperature": 0,
        "top_p": 0.9,
        "max_tokens": 50,
        "stop": ["\n"],
        "seed": 42,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    h_non_stream = build_exact_cache_hash(
        cache_namespace="ns1", model_alias="fast", messages=msgs, raw_payload=base
    )
    h_stream = build_exact_cache_hash(
        cache_namespace="ns1",
        model_alias="fast",
        messages=[{"role": "user", "content": "Explain caching cleanly"}],
        raw_payload={
            **base,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert h_non_stream == h_stream
    assert len(h_non_stream) == 64
    redis_key = exact_cache_redis_key(h_non_stream)
    assert redis_key.startswith("gw:cache:exact:")
    assert "Explain" not in redis_key

    # Every output-affecting parameter produces a distinct hash
    for field, alt in (
        ("temperature", 0.2),
        ("top_p", 0.8),
        ("max_tokens", 100),
        ("stop", ["END"]),
        ("seed", 99),
        ("response_format", {"type": "text"}),
        ("presence_penalty", 0.5),
    ):
        changed = build_exact_cache_hash(
            cache_namespace="ns1",
            model_alias="fast",
            messages=msgs,
            raw_payload={**base, field: alt},
        )
        assert changed != h_non_stream, f"Changing {field} must change cache key"

    assert (
        build_exact_cache_hash(
            cache_namespace="ns2", model_alias="fast", messages=msgs, raw_payload=base
        )
        != h_non_stream
    )
    assert (
        build_exact_cache_hash(
            cache_namespace="ns1", model_alias="strong", messages=msgs, raw_payload=base
        )
        != h_non_stream
    )


def test_eligibility_and_response_cacheability_rules() -> None:
    assert evaluate_request_eligibility(
        temperature=0.0, raw_payload={}, cache_header=None, max_temperature=0.3
    ).eligible
    assert evaluate_request_eligibility(
        temperature=0.3, raw_payload={}, cache_header=None, max_temperature=0.3
    ).eligible
    assert not evaluate_request_eligibility(
        temperature=None, raw_payload={}, cache_header=None, max_temperature=0.3
    ).eligible
    assert not evaluate_request_eligibility(
        temperature=0.5, raw_payload={}, cache_header=None, max_temperature=0.3
    ).eligible
    assert not evaluate_request_eligibility(
        temperature=0.0,
        raw_payload={"tools": [{"type": "function"}]},
        cache_header=None,
        max_temperature=0.3,
    ).eligible
    assert not evaluate_request_eligibility(
        temperature=0.0,
        raw_payload={"tool_choice": "auto"},
        cache_header=None,
        max_temperature=0.3,
    ).eligible
    assert not evaluate_request_eligibility(
        temperature=0.0, raw_payload={}, cache_header="bypass", max_temperature=0.3
    ).eligible
    assert not evaluate_request_eligibility(
        temperature=0.0, raw_payload={}, cache_header="no-store", max_temperature=0.3
    ).eligible

    assert is_response_cacheable({"choices": [{"finish_reason": "stop"}]})
    assert is_response_cacheable({"choices": [{"finish_reason": "length"}]})
    assert not is_response_cacheable({"choices": [{"finish_reason": "tool_calls"}]})
    assert not is_response_cacheable({"choices": [{"finish_reason": "content_filter"}]})
    assert not is_response_cacheable({"choices": []})


async def test_shared_cache_entry_across_streaming_and_non_streaming_plus_headers() -> None:
    upstream_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            chunks = [
                b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":10,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n',
                b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":10,'
                b'"model":"mock-small","choices":[{"index":0,"delta":'
                b'{"content":"cached answer"},"finish_reason":null}]}\n\n',
                b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":10,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
                b'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":10,'
                b'"model":"mock-small","choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}\n\n',
                b"data: [DONE]\n\n",
            ]
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=b"".join(chunks)
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ns1",
                "object": "chat.completion",
                "created": 10,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "cached answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            },
        )

    persisted: list[RequestLog] = []

    class _FakeSession:
        def add_all(self, objs: list[RequestLog]) -> None:
            persisted.extend(objs)

        async def commit(self) -> None:
            return None

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    fake_redis = _InMemoryExactCacheRedis()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="cache-admin-secret-token"),
        http_client=http_client,
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
    )
    key = _key("00000000-0000-0000-0000-000000000301", "ns-one", rpm=5, tpm=100)
    app.dependency_overrides[require_api_key] = lambda: key

    req_body = {
        "model": "fast",
        "messages": [{"role": "user", "content": "what is caching"}],
        "temperature": 0.0,
        "max_tokens": 20,
    }

    try:
        with TestClient(app) as client:
            # 1. Streaming MISS -> upstream called (1), stores unified entry
            r_miss = client.post("/v1/chat/completions", json={**req_body, "stream": True})
            assert r_miss.status_code == 200
            assert r_miss.headers["X-GW-Cache"] == "MISS"
            assert r_miss.headers["X-GW-Provider"] == "mock"
            assert upstream_calls == 1

            # 2. Non-streaming HIT-EXACT from streaming write -> zero upstream calls
            r_hit_ns = client.post("/v1/chat/completions", json={**req_body, "stream": False})
            assert r_hit_ns.status_code == 200
            assert r_hit_ns.headers["X-GW-Cache"] == "HIT-EXACT"
            assert r_hit_ns.headers["X-GW-Provider"] == "cache"
            assert r_hit_ns.json()["choices"][0]["message"]["content"] == "cached answer"
            assert upstream_calls == 1
            # RPM counted (5 -> 3), TPM refunded (100 - 6 = 94; hit added 0 TPM cost)
            assert r_hit_ns.headers["X-RateLimit-Remaining"] == "3"
            assert r_hit_ns.headers["X-RateLimit-Remaining-Tokens"] == "94"

            # 3. Streaming HIT-EXACT -> replayed as SSE without upstream call
            r_hit_st = client.post(
                "/v1/chat/completions",
                json={**req_body, "stream": True, "stream_options": {"include_usage": True}},
            )
            assert r_hit_st.status_code == 200
            assert r_hit_st.headers["X-GW-Cache"] == "HIT-EXACT"
            assert r_hit_st.headers["X-GW-Provider"] == "cache"
            assert "cached" in r_hit_st.text
            assert '"usage"' in r_hit_st.text
            assert r_hit_st.text.endswith("data: [DONE]\n\n")
            assert upstream_calls == 1

            # 4. Bypass header -> skips cache, calls upstream (2), X-GW-Cache=BYPASS
            r_bypass = client.post(
                "/v1/chat/completions",
                json=req_body,
                headers={"X-GW-Cache": "bypass"},
            )
            assert r_bypass.status_code == 200
            assert r_bypass.headers["X-GW-Cache"] == "BYPASS"
            assert upstream_calls == 2

            # 5. no-store header -> BYPASS, calls upstream (3)
            r_nostore = client.post(
                "/v1/chat/completions",
                json=req_body,
                headers={"X-GW-Cache": "no-store"},
            )
            assert r_nostore.status_code == 200
            assert r_nostore.headers["X-GW-Cache"] == "BYPASS"
            assert upstream_calls == 3

        assert len(persisted) == 5
        assert persisted[0].cache_status == "MISS"
        assert persisted[0].cost_usd > Decimal("0")
        assert persisted[1].cache_status == "HIT-EXACT"
        assert persisted[1].cost_usd == Decimal("0")
        assert persisted[2].cache_status == "HIT-EXACT"
        assert persisted[2].cost_usd == Decimal("0")
        assert persisted[3].cache_status == "BYPASS"
    finally:
        await http_client.aclose()


async def test_per_key_isolation_and_shared_namespace_opt_in() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{calls}",
                "object": "chat.completion",
                "created": 10,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"ans-{calls}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )

    fake_redis = _InMemoryExactCacheRedis()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="cache-admin-secret-token"),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )

    key_a = _key("00000000-0000-0000-0000-000000000401", "ns-alpha")
    key_b = _key("00000000-0000-0000-0000-000000000402", "ns-beta")
    key_c = _key("00000000-0000-0000-0000-000000000403", "shared-team")
    key_d = _key("00000000-0000-0000-0000-000000000404", "shared-team")
    active = [key_a]
    app.dependency_overrides[require_api_key] = lambda: active[0]

    payload = {
        "model": "fast",
        "messages": [{"role": "user", "content": "isolation test"}],
        "temperature": 0.0,
    }

    try:
        with TestClient(app) as client:
            r_a = client.post("/v1/chat/completions", json=payload)
            assert r_a.headers["X-GW-Cache"] == "MISS"
            assert r_a.json()["choices"][0]["message"]["content"] == "ans-1"

            # Different key & different namespace -> must MISS and never receive key A's answer
            active[0] = key_b
            r_b = client.post("/v1/chat/completions", json=payload)
            assert r_b.headers["X-GW-Cache"] == "MISS"
            assert r_b.json()["choices"][0]["message"]["content"] == "ans-2"

            # Two keys explicitly sharing "shared-team" -> key C populates, key D hits!
            active[0] = key_c
            r_c = client.post("/v1/chat/completions", json=payload)
            assert r_c.headers["X-GW-Cache"] == "MISS"
            assert r_c.json()["choices"][0]["message"]["content"] == "ans-3"

            active[0] = key_d
            r_d = client.post("/v1/chat/completions", json=payload)
            assert r_d.headers["X-GW-Cache"] == "HIT-EXACT"
            assert r_d.json()["choices"][0]["message"]["content"] == "ans-3"
    finally:
        await http_client.aclose()


async def test_errors_and_partial_streams_are_never_cached_and_redis_down_fails_open() -> None:
    # 1. Partial/disconnected stream is never cached
    gate = asyncio.Event()

    class _DisconnectStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"partial"},'
                b'"finish_reason":null}]}\n\n'
            )
            await asyncio.wait_for(gate.wait(), timeout=2.0)

    def stream_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_DisconnectStream()
        )

    fake_redis = _InMemoryExactCacheRedis()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(stream_handler))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="cache-admin-secret-token"),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    key = _key("00000000-0000-0000-0000-000000000501", "partial-ns")
    app.dependency_overrides[require_api_key] = lambda: key

    body = json.dumps(
        {
            "model": "fast",
            "messages": [{"role": "user", "content": "partial"}],
            "temperature": 0.0,
            "stream": True,
        }
    ).encode()
    scope = {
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
    recv_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await recv_q.put({"type": "http.request", "body": body, "more_body": False})
    send_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    try:
        app_task = asyncio.create_task(app(scope, recv_q.get, send_q.put))
        await asyncio.wait_for(send_q.get(), timeout=2.0)
        await asyncio.wait_for(send_q.get(), timeout=2.0)
        await recv_q.put({"type": "http.disconnect"})
        await asyncio.wait_for(app_task, timeout=2.0)
        assert fake_redis.kv == {}
    finally:
        gate.set()
        await http_client.aclose()

    # 2. Redis down -> ExactCache skips during backoff and fails open to provider
    now = [100.0]
    eval_calls = 0

    class _DownCacheRedis:
        async def eval(self, *_args: object) -> Any:
            nonlocal eval_calls
            eval_calls += 1
            raise RedisConnectionError("Redis down")

        async def aclose(self) -> None:
            return None

    backoff = RedisBackoff(backoff_seconds=5.0, clock=lambda: now[0])
    cache = ExactCache(ttl_seconds=60, max_entries=10, backoff=backoff)
    down = _DownCacheRedis()

    assert await cache.get(down, "abc") is None  # type: ignore[arg-type]
    assert eval_calls == 1
    # Subsequent set and get within 5s backoff skip Redis completely
    assert await cache.set(down, "abc", {"choices": [{"finish_reason": "stop"}]}) is False  # type: ignore[arg-type]
    assert await cache.get(down, "abc") is None  # type: ignore[arg-type]
    assert eval_calls == 1

    # End-to-end with Redis down still serves 200 from mock provider with X-GW-Cache: MISS
    mock_app = create_mock_app(MockSettings(output_tokens=3))
    mock_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app2 = create_app(
        settings=Settings(_env_file=None, admin_token="cache-admin-secret-token"),
        http_client=mock_http,
        redis_client=down,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    app2.dependency_overrides[require_api_key] = lambda: key
    try:
        with TestClient(app2) as client:
            ok = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.0,
                },
            )
            assert ok.status_code == 200
            assert ok.headers["X-GW-Cache"] == "MISS"
    finally:
        await mock_http.aclose()


async def test_unknown_extra_fields_never_share_cache_entry() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        vendor = body.get("vendor_custom", "none")
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-v-{calls}",
                "object": "chat.completion",
                "created": 10,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"vendor={vendor}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )

    fake_redis = _InMemoryExactCacheRedis()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="cache-admin-secret-token"),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    key = _key("00000000-0000-0000-0000-000000000601", "vendor-ns")
    app.dependency_overrides[require_api_key] = lambda: key

    base_req = {
        "model": "fast",
        "messages": [{"role": "user", "content": "same prompt"}],
        "temperature": 0.0,
    }
    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/v1/chat/completions", json={**base_req, "vendor_custom": "alpha"}
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"
            assert r1.json()["choices"][0]["message"]["content"] == "vendor=alpha"

            # Same request except different unknown extra field -> must NOT hit alpha
            r2 = client.post(
                "/v1/chat/completions", json={**base_req, "vendor_custom": "beta"}
            )
            assert r2.status_code == 200
            assert r2.headers["X-GW-Cache"] == "MISS"
            assert r2.json()["choices"][0]["message"]["content"] == "vendor=beta"

            # Same request omitting the unknown field -> must MISS again
            r3 = client.post("/v1/chat/completions", json=base_req)
            assert r3.status_code == 200
            assert r3.headers["X-GW-Cache"] == "MISS"
            assert r3.json()["choices"][0]["message"]["content"] == "vendor=none"
            assert calls == 3

            # Repeating with identical unknown field -> hits
            r4 = client.post(
                "/v1/chat/completions", json={**base_req, "vendor_custom": "alpha"}
            )
            assert r4.status_code == 200
            assert r4.headers["X-GW-Cache"] == "HIT-EXACT"
            assert r4.headers["X-GW-Provider"] == "cache"
            assert r4.json()["choices"][0]["message"]["content"] == "vendor=alpha"
            assert calls == 3
    finally:
        await http_client.aclose()


async def test_cache_max_entry_bytes_skips_oversized_responses() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        content = "ok" if prompt == "small" else ("x" * 300)
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-sz-{calls}",
                "object": "chat.completion",
                "created": 10,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 10, "total_tokens": 12},
            },
        )

    fake_redis = _InMemoryExactCacheRedis()
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="cache-admin-secret-token",
            cache_max_entry_bytes=260,
        ),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
    )
    key = _key("00000000-0000-0000-0000-000000000701", "size-ns")
    app.dependency_overrides[require_api_key] = lambda: key

    try:
        with TestClient(app) as client:
            small_req = {
                "model": "fast",
                "messages": [{"role": "user", "content": "small"}],
                "temperature": 0.0,
            }
            s1 = client.post("/v1/chat/completions", json=small_req)
            s2 = client.post("/v1/chat/completions", json=small_req)
            assert s1.headers["X-GW-Cache"] == "MISS"
            assert s2.headers["X-GW-Cache"] == "HIT-EXACT"
            assert calls == 1

            large_req = {
                "model": "fast",
                "messages": [{"role": "user", "content": "large"}],
                "temperature": 0.0,
            }
            l1 = client.post("/v1/chat/completions", json=large_req)
            l2 = client.post("/v1/chat/completions", json=large_req)
            assert l1.status_code == 200 and l1.headers["X-GW-Cache"] == "MISS"
            assert l2.status_code == 200 and l2.headers["X-GW-Cache"] == "MISS"
            assert calls == 3
    finally:
        await http_client.aclose()
