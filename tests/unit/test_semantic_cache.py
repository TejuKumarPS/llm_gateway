"""Unit tests for S15 semantic caching, /readyz readiness, filtering, and fail-open."""

import asyncio
import json
import math
import re
import struct
import time
import uuid
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import httpx
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError

from app.api.health import router as health_router
from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import Settings
from app.core.redis_backoff import RedisBackoff
from app.db.log_writer import RequestLogWriter
from app.db.models import RequestLog
from app.main import create_app
from app.pipeline.semantic_cache import (
    DEFAULT_SEMANTIC_DIM,
    DeterministicFakeEmbedder,
    SemanticCache,
    build_semantic_context_hash,
    escape_tag_value,
    extract_last_user_message,
    truncate_to_token_limit,
)
from tests.unit.test_cache import _InMemoryExactCacheRedis

_TAG_QUERY_RE = re.compile(r"@(\w+):\{((?:\\.|[^}])+)\}")


def _unescape_tag(val: str) -> str:
    return re.sub(r"\\(.)", r"\1", val)


def _cosine_distance(a_bytes: bytes, b_bytes: bytes, dim: int = DEFAULT_SEMANTIC_DIM) -> float:
    a = struct.unpack(f"<{dim}f", a_bytes)
    b = struct.unpack(f"<{dim}f", b_bytes)
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    cos_sim = dot / (na * nb)
    return 1.0 - cos_sim


class _InMemoryVectorSearchRedis(_InMemoryExactCacheRedis):
    """Extends the exact-cache double with in-memory HNSW-style cosine KNN & TAG filtering."""

    def __init__(self, *, non_zero_db: bool = False) -> None:
        super().__init__()
        self.non_zero_db = non_zero_db
        self.indexes: dict[str, str] = {}
        self.hashes: dict[str, dict[str, Any]] = {}
        self.search_calls = 0
        self.raise_on_search: Exception | None = None

    class _FakePipe:
        def __init__(self, parent: "_InMemoryVectorSearchRedis") -> None:
            self.parent = parent
            self.ops: list[tuple[str, Any]] = []

        async def __aenter__(self) -> "_InMemoryVectorSearchRedis._FakePipe":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        def hset(self, key: str, mapping: dict[str, Any]) -> None:
            self.ops.append(("hset", (key, dict(mapping))))

        def expire(self, key: str, ttl: int) -> None:
            self.ops.append(("expire", (key, ttl)))

        async def execute(self) -> list[Any]:
            for op, data in self.ops:
                if op == "hset":
                    k, mapping = data
                    self.parent.hashes[k] = mapping
            return [True] * len(self.ops)

    def pipeline(self, transaction: bool = True) -> _FakePipe:
        del transaction
        return self._FakePipe(self)

    class _FakeFT:
        def __init__(self, parent: "_InMemoryVectorSearchRedis", index_name: str) -> None:
            self.parent = parent
            self.index_name = index_name

        async def info(self) -> dict[str, Any]:
            if self.index_name not in self.parent.indexes:
                raise ResponseError(f"Unknown index name '{self.index_name}'")
            return {"index_name": self.index_name}

        async def create_index(self, _schema: Any, definition: Any = None) -> str:
            if self.parent.non_zero_db:
                raise ResponseError("Cannot create index on db != 0")
            prefix = "gw:cache:sem:"
            args = getattr(definition, "args", None) or []
            if "PREFIX" in args:
                idx = args.index("PREFIX")
                if idx + 2 < len(args):
                    prefix = str(args[idx + 2])
            self.parent.indexes[self.index_name] = prefix
            return "OK"

        async def search(self, query: Any, query_params: dict[str, Any] | None = None) -> Any:
            self.parent.search_calls += 1
            if self.parent.raise_on_search is not None:
                raise self.parent.raise_on_search
            if self.index_name not in self.parent.indexes:
                raise ResponseError(f"no such index {self.index_name}")

            prefix = self.parent.indexes[self.index_name]
            q_str = query.query_string()
            tags = {
                m.group(1): _unescape_tag(m.group(2)) for m in _TAG_QUERY_RE.finditer(q_str)
            }
            vec_bytes = (query_params or {})["vec"]

            candidates: list[tuple[float, str, dict[str, Any]]] = []
            for key, doc in self.parent.hashes.items():
                if not key.startswith(prefix):
                    continue
                if any(str(doc.get(tk, "")) != tv for tk, tv in tags.items()):
                    continue
                dist = _cosine_distance(vec_bytes, doc["embedding"])
                candidates.append((dist, key, doc))

            candidates.sort(key=lambda item: item[0])
            if not candidates:
                return SimpleNamespace(docs=[])
            best_dist, best_key, best_doc = candidates[0]
            return SimpleNamespace(
                docs=[
                    SimpleNamespace(
                        id=best_key,
                        score=str(best_dist),
                        response_json=best_doc["response_json"],
                        model_alias=best_doc["model_alias"],
                        created_at=best_doc["created_at"],
                        guard_features_json=best_doc.get("guard_features_json", ""),
                    )
                ]
            )

    def ft(self, index_name: str = "idx:gw_sem_cache") -> _FakeFT:
        return self._FakeFT(self, index_name)

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        if "HSET" in script and "ZPOPMIN" in script:
            key, lru_key = str(args[0]), str(args[1])
            ttl, max_entries = int(args[2]), int(args[3])
            del ttl
            self.hashes[key] = {
                "namespace": str(args[4]),
                "context_hash": str(args[5]),
                "model_alias": str(args[6]),
                "params_hash": str(args[7]),
                "embedding": args[8],
                "response_json": str(args[9]),
                "created_at": str(args[10]),
                "guard_features_json": str(args[11]) if len(args) > 11 else "",
            }
            z = self.zsets.setdefault(lru_key, {})
            z[key] = self.now_ms
            self.now_ms += 1
            if max_entries > 0 and len(z) > max_entries:
                excess = len(z) - max_entries
                oldest = sorted(z.items(), key=lambda kv: kv[1])[:excess]
                for m, _ in oldest:
                    del z[m]
                    self.hashes.pop(m, None)
            return 1

        if "EXISTS" in script and "ZADD" in script:
            lru_key, member = str(args[0]), str(args[1])
            if member in self.hashes:
                z = self.zsets.setdefault(lru_key, {})
                z[member] = self.now_ms
                self.now_ms += 1
            return 1

        return await super().eval(script, numkeys, *args)

    async def ping(self) -> bool:
        return True


def _unit_vec(angle_rad: float, dim: int = DEFAULT_SEMANTIC_DIM) -> list[float]:
    vec = [0.0] * dim
    vec[0] = math.cos(angle_rad)
    vec[1] = math.sin(angle_rad)
    return vec


def _key(
    uid: str, namespace: str, *, semantic_cache_enabled: bool | None = True
) -> AuthenticatedKey:
    return AuthenticatedKey(
        id=uuid.UUID(uid),
        name=f"key-{namespace}",
        key_prefix="gw_live_sem",
        rpm_limit=100,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace=namespace,
        is_active=True,
        semantic_cache_enabled=semantic_cache_enabled,
    )


def test_last_user_extraction_token_truncation_and_context_hash() -> None:
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "  second question  "},
    ]
    extracted = extract_last_user_message(msgs)
    assert extracted == (3, "second question")

    ctx_multi = build_semantic_context_hash(msgs, last_user_idx=3)
    ctx_single = build_semantic_context_hash(
        [{"role": "user", "content": "second question"}], last_user_idx=0
    )
    assert ctx_multi != ctx_single

    # Multimodal content extraction
    mm = [{"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "image_url"}]}]
    assert extract_last_user_message(mm) == (0, "hello")

    # System-only prompt has no user message -> None
    assert extract_last_user_message([{"role": "system", "content": "only system"}]) is None

    # Token truncation limits input length deterministically
    long_text = " ".join(["token"] * 100)
    truncated = truncate_to_token_limit(long_text, max_tokens=10)
    assert len(truncated) < len(long_text)

    # Tag escaping protects special namespace characters
    assert escape_tag_value("org-1:alpha") == r"org\-1\:alpha"


async def test_embed_runs_in_thread_pool_with_bounded_concurrency() -> None:
    active = 0
    max_seen = 0
    threads_used: set[int] = set()

    class _TrackedEmbedder(DeterministicFakeEmbedder):
        def encode_sync(self, text: str) -> bytes:
            nonlocal active, max_seen
            import threading

            threads_used.add(threading.get_ident())
            active += 1
            max_seen = max(max_seen, active)
            time.sleep(0.03)
            try:
                return super().encode_sync(text)
            finally:
                active -= 1

    import threading

    main_thread = threading.get_ident()
    embedder = _TrackedEmbedder(max_concurrency=2, loaded=True)

    results = await asyncio.gather(*(embedder.embed_async(f"prompt {i}") for i in range(6)))
    assert len(results) == 6
    assert max_seen <= 2
    assert main_thread not in threads_used


async def test_readyz_fails_until_embedder_loaded_and_services_healthy() -> None:
    fake_redis = _InMemoryVectorSearchRedis()

    class _HealthySession:
        async def execute(self, *_args: object) -> None:
            return None

        async def __aenter__(self) -> "_HealthySession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    embedder = DeterministicFakeEmbedder(loaded=False)
    sem_cache = SemanticCache(embedder=embedder)
    app = create_app(
        settings=Settings(_env_file=None, admin_token="readyz-secret-token"),
        session_factory=lambda: _HealthySession(),  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        semantic_cache=sem_cache,
    )

    # Before lifespan loads the embedder, /readyz must fail with 503 while /healthz is 200
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gw.test"
    ) as client:
        hz = await client.get("/healthz")
        rz = await client.get("/readyz")
        assert hz.status_code == 200
        assert rz.status_code == 503
        assert rz.json()["checks"]["embedder"] == "not_loaded"

    # Once lifespan runs startup, embedder is loaded + index created -> /readyz returns 200
    with TestClient(app) as sync_client:
        rz_ok = sync_client.get("/readyz")
        assert rz_ok.status_code == 200
        assert rz_ok.json() == {
            "status": "ok",
            "checks": {"embedder": "ok", "redis": "ok", "postgres": "ok"},
        }
        assert "idx:gw_sem_cache" in fake_redis.indexes
        assert health_router is not None


async def test_semantic_hit_threshold_boundary_isolation_multiturn_debug_and_logs() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-sem-{calls}",
                "object": "chat.completion",
                "created": 100,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"ans-{calls}:{prompt}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    # cos(0)=1.0 (anchor); cos(acos(0.925))=0.925 (>=0.92 HIT); cos(acos(0.915))=0.915 (<0.92 MISS)
    embedder = DeterministicFakeEmbedder(
        vector_map={
            "anchor query": _unit_vec(0.0),
            "just above threshold": _unit_vec(math.acos(0.925)),
            "just below threshold": _unit_vec(math.acos(0.915)),
        },
        loaded=False,
    )
    fake_redis = _InMemoryVectorSearchRedis()
    persisted: list[RequestLog] = []

    class _FakeSession:
        def add_all(self, objs: list[RequestLog]) -> None:
            persisted.extend(objs)

        async def commit(self) -> None:
            return None

        async def execute(self, *_args: object) -> None:
            return None

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    sem_cache = SemanticCache(embedder=embedder, threshold=0.92)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = Settings(_env_file=None, admin_token="sem-admin-secret", debug=False)
    app = create_app(
        settings=settings,
        http_client=http_client,
        session_factory=lambda: _FakeSession(),  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
        semantic_cache=sem_cache,
    )

    k1 = _key("00000000-0000-0000-0000-000000000801", "ns-one")
    k2 = _key("00000000-0000-0000-0000-000000000802", "ns-two")
    active = [k1]
    app.dependency_overrides[require_api_key] = lambda: active[0]

    try:
        with TestClient(app) as client:
            # Verify ensure_index is idempotent when invoked repeatedly
            assert await sem_cache.ensure_index(fake_redis) is True  # type: ignore[arg-type]

            # 1. Seed single-turn entry in ns-one with system prompt "sys-A"
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-A"},
                        {"role": "user", "content": "anchor query"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"
            assert calls == 1

            # 2. Same ns, same context, similarity 0.925 (>= 0.92) -> HIT-SEMANTIC!
            #    debug=False -> X-GW-Similarity MUST NOT be present on response headers
            r_above = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-A"},
                        {"role": "user", "content": "just above threshold"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_above.status_code == 200
            assert r_above.headers["X-GW-Cache"] == "HIT-SEMANTIC"
            assert r_above.headers["X-GW-Provider"] == "cache"
            assert "X-GW-Similarity" not in r_above.headers
            assert r_above.json()["choices"][0]["message"]["content"] == "ans-1:anchor query"
            assert calls == 1

            # 3. Streaming semantic hit -> replayed as SSE with X-GW-Cache: HIT-SEMANTIC
            app.state.settings = Settings(
                _env_file=None, admin_token="sem-admin-secret", debug=True
            )
            r_stream_hit = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-A"},
                        {"role": "user", "content": "just above threshold"},
                    ],
                    "temperature": 0.0,
                    "stream": True,
                },
            )
            assert r_stream_hit.status_code == 200
            assert r_stream_hit.headers["X-GW-Cache"] == "HIT-SEMANTIC"
            assert r_stream_hit.headers["X-GW-Provider"] == "cache"
            assert float(r_stream_hit.headers["X-GW-Similarity"]) >= 0.92
            assert "ans-1:anchor " in r_stream_hit.text
            assert "query" in r_stream_hit.text
            assert calls == 1

            # 4. Exact hit takes precedence over semantic lookup
            searches_before = fake_redis.search_calls
            r_exact = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-A"},
                        {"role": "user", "content": "anchor query"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_exact.headers["X-GW-Cache"] == "HIT-EXACT"
            assert fake_redis.search_calls == searches_before

            # 5. Similarity 0.915 (< 0.92) -> MISS!
            r_below = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-A"},
                        {"role": "user", "content": "just below threshold"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_below.headers["X-GW-Cache"] == "MISS"
            assert calls == 2

            # 6. Different context (system prompt sys-B) with identical prompt -> MISS!
            r_diff_ctx = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-B"},
                        {"role": "user", "content": "anchor query"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_diff_ctx.headers["X-GW-Cache"] == "MISS"
            assert calls == 3

            # 7. Multi-turn conversation must NOT match single-turn entry with same last user text!
            r_multi = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-A"},
                        {"role": "user", "content": "earlier turn"},
                        {"role": "assistant", "content": "earlier answer"},
                        {"role": "user", "content": "anchor query"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_multi.headers["X-GW-Cache"] == "MISS"
            assert calls == 4

            # 8. Different namespace (ns-two) must NEVER semantic-hit ns-one's entry!
            active[0] = k2
            r_other_ns = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-A"},
                        {"role": "user", "content": "anchor query"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_other_ns.headers["X-GW-Cache"] == "MISS"
            assert calls == 5

            # 9. Ineligible requests bypass both exact and semantic caches
            r_bypass = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "sys-A"},
                        {"role": "user", "content": "anchor query"},
                    ],
                    "temperature": 0.8,
                },
            )
            assert r_bypass.headers["X-GW-Cache"] == "BYPASS"
            assert calls == 6

        sem_logs = [row for row in persisted if row.cache_status == "HIT-SEMANTIC"]
        assert len(sem_logs) == 2
        assert all(row.cost_usd == Decimal("0") for row in sem_logs)
        assert all(
            row.similarity_score is not None and row.similarity_score >= 0.92
            for row in sem_logs
        )
    finally:
        await http_client.aclose()


async def test_semantic_embed_and_redis_vector_failures_fail_open_with_backoff() -> None:
    now = [100.0]

    class _BrokenEmbedder(DeterministicFakeEmbedder):
        def __init__(self) -> None:
            super().__init__(loaded=True)
            self.calls = 0

        async def embed_async(self, text: str) -> bytes:
            self.calls += 1
            raise RuntimeError("embedding failure")

    embed_backoff = RedisBackoff(backoff_seconds=5.0, clock=lambda: now[0])
    broken_embedder = _BrokenEmbedder()
    sem_fail_embed = SemanticCache(
        embedder=broken_embedder,
        redis_backoff=RedisBackoff(backoff_seconds=5.0, clock=lambda: now[0]),
        embed_backoff=embed_backoff,
    )
    fake_redis = _InMemoryVectorSearchRedis()

    # 1. Embed failure triggers embed_backoff and skips repeat calls within 5s
    res1 = await sem_fail_embed.lookup(
        fake_redis,  # type: ignore[arg-type]
        namespace="ns",
        model_alias="fast",
        context_hash="ctx",
        last_user_text="hello",
    )
    res2 = await sem_fail_embed.lookup(
        fake_redis,  # type: ignore[arg-type]
        namespace="ns",
        model_alias="fast",
        context_hash="ctx",
        last_user_text="hello",
    )
    assert res1.hit is None and res2.hit is None
    assert broken_embedder.calls == 1

    # 2. Redis vector search error fails open with shared RedisBackoff
    vec_backoff = RedisBackoff(backoff_seconds=5.0, clock=lambda: now[0])
    sem_fail_vec = SemanticCache(
        embedder=DeterministicFakeEmbedder(loaded=True),
        redis_backoff=vec_backoff,
    )
    await sem_fail_vec.ensure_index(fake_redis)  # type: ignore[arg-type]
    fake_redis.raise_on_search = RedisConnectionError("Redis Stack unavailable")
    v1 = await sem_fail_vec.lookup(
        fake_redis,  # type: ignore[arg-type]
        namespace="ns",
        model_alias="fast",
        context_hash="ctx",
        last_user_text="hello",
    )
    calls_after_first_err = fake_redis.search_calls
    v2 = await sem_fail_vec.lookup(
        fake_redis,  # type: ignore[arg-type]
        namespace="ns",
        model_alias="fast",
        context_hash="ctx",
        last_user_text="hello",
    )
    assert v1.hit is None and v2.hit is None
    assert fake_redis.search_calls == calls_after_first_err

    # 3. Non-zero DB index refusal degrades gracefully without poisoning shared redis_backoff
    non_zero_redis = _InMemoryVectorSearchRedis(non_zero_db=True)
    shared_backoff = RedisBackoff(backoff_seconds=5.0, clock=lambda: now[0])
    sem_nonzero = SemanticCache(
        embedder=DeterministicFakeEmbedder(loaded=True),
        redis_backoff=shared_backoff,
    )
    assert await sem_nonzero.ensure_index(non_zero_redis) is False  # type: ignore[arg-type]
    assert shared_backoff.should_skip() is False


async def test_semantic_params_hash_separates_max_tokens_and_response_format() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-p-{calls}",
                "object": "chat.completion",
                "created": 100,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"ans-{calls}-mt={body.get('max_tokens')}",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    embedder = DeterministicFakeEmbedder(
        vector_map={
            "summarize caching": _unit_vec(0.0),
            "please summarize caching": _unit_vec(math.acos(0.96)),
        },
        loaded=False,
    )
    fake_redis = _InMemoryVectorSearchRedis()
    sem_cache = SemanticCache(embedder=embedder, threshold=0.92)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="sem-param-secret-token", debug=True),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        semantic_cache=sem_cache,
    )
    k = _key("00000000-0000-0000-0000-000000000811", "param-ns")
    app.dependency_overrides[require_api_key] = lambda: k

    try:
        with TestClient(app) as client:
            # Seed with max_tokens=20 and json response_format
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "summarize caching"}],
                    "temperature": 0.0,
                    "max_tokens": 20,
                    "response_format": {"type": "json_object"},
                },
            )
            assert r1.headers["X-GW-Cache"] == "MISS"
            assert calls == 1

            # Different max_tokens (50 != 20) -> MUST NOT semantic-hit!
            r_mt = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "please summarize caching"}],
                    "temperature": 0.0,
                    "max_tokens": 50,
                    "response_format": {"type": "json_object"},
                },
            )
            assert r_mt.headers["X-GW-Cache"] == "MISS"
            assert calls == 2

            # Different response_format (text != json_object) -> MUST NOT semantic-hit!
            r_rf = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "please summarize caching"}],
                    "temperature": 0.0,
                    "max_tokens": 20,
                    "response_format": {"type": "text"},
                },
            )
            assert r_rf.headers["X-GW-Cache"] == "MISS"
            assert calls == 3

            # Identical parameters (max_tokens=20, response_format=json_object) -> HIT-SEMANTIC!
            r_hit = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "please summarize caching"}],
                    "temperature": 0.0,
                    "max_tokens": 20,
                    "response_format": {"type": "json_object"},
                },
            )
            assert r_hit.headers["X-GW-Cache"] == "HIT-SEMANTIC"
            assert r_hit.json()["choices"][0]["message"]["content"] == "ans-1-mt=20"
            assert calls == 3
    finally:
        await http_client.aclose()


async def test_l2_normalization_and_known_vector_distance_to_similarity() -> None:
    unnormalized = [3.0, 4.0] + [0.0] * (DEFAULT_SEMANTIC_DIM - 2)
    embedder = DeterministicFakeEmbedder(
        vector_map={
            "base": unnormalized,  # Expected normalized: [0.6, 0.8, 0, ...]
            "same_dir": [6.0, 8.0] + [0.0] * (DEFAULT_SEMANTIC_DIM - 2),
            "orthogonal": [-0.8, 0.6] + [0.0] * (DEFAULT_SEMANTIC_DIM - 2),
            "opposite": [-0.6, -0.8] + [0.0] * (DEFAULT_SEMANTIC_DIM - 2),
        },
        loaded=True,
    )
    vec_base = await embedder.embed_async("base")
    unpacked = struct.unpack(f"<{DEFAULT_SEMANTIC_DIM}f", vec_base)
    l2_norm = math.sqrt(sum(x * x for x in unpacked))
    assert math.isclose(l2_norm, 1.0, rel_tol=1e-6)
    assert math.isclose(unpacked[0], 0.6, rel_tol=1e-6)
    assert math.isclose(unpacked[1], 0.8, rel_tol=1e-6)

    fake_redis = _InMemoryVectorSearchRedis()
    sem_cache = SemanticCache(embedder=embedder, threshold=0.92)
    await sem_cache.ensure_index(fake_redis)  # type: ignore[arg-type]

    resp = {
        "id": "known-1",
        "object": "chat.completion",
        "created": 1,
        "model": "mock-small",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
    }
    assert await sem_cache.store(
        fake_redis,  # type: ignore[arg-type]
        namespace="ns",
        model_alias="fast",
        context_hash="ctx",
        params_hash="prm",
        last_user_text="base",
        response=resp,
    )

    same = await sem_cache.lookup(
        fake_redis,  # type: ignore[arg-type]
        namespace="ns",
        model_alias="fast",
        context_hash="ctx",
        params_hash="prm",
        last_user_text="same_dir",
    )
    assert same.hit is not None
    assert same.similarity is not None and math.isclose(same.similarity, 1.0, rel_tol=1e-5)

    ortho = await sem_cache.lookup(
        fake_redis,  # type: ignore[arg-type]
        namespace="ns",
        model_alias="fast",
        context_hash="ctx",
        params_hash="prm",
        last_user_text="orthogonal",
    )
    assert ortho.hit is None
    assert ortho.similarity is not None and math.isclose(ortho.similarity, 0.0, abs_tol=1e-5)

    opp = await sem_cache.lookup(
        fake_redis,  # type: ignore[arg-type]
        namespace="ns",
        model_alias="fast",
        context_hash="ctx",
        params_hash="prm",
        last_user_text="opposite",
    )
    assert opp.hit is None
    assert opp.similarity is not None and math.isclose(opp.similarity, -1.0, abs_tol=1e-5)


async def test_startup_embedder_load_failure_reports_not_ready_and_serves_requests() -> None:
    class _StartupBrokenEmbedder(DeterministicFakeEmbedder):
        def load(self) -> None:
            raise RuntimeError("corrupt model weights")

    class _HealthySession:
        async def execute(self, *_args: object) -> None:
            return None

        async def __aenter__(self) -> "_HealthySession":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    fake_redis = _InMemoryVectorSearchRedis()

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "up-1",
                "object": "chat.completion",
                "created": 1,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "served-without-semantic"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sem_cache = SemanticCache(embedder=_StartupBrokenEmbedder(loaded=False))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="startup-fail-admin-token"),
        http_client=http_client,
        session_factory=lambda: _HealthySession(),  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        semantic_cache=sem_cache,
    )
    k = _key("00000000-0000-0000-0000-000000000812", "startup-fail-ns")
    app.dependency_overrides[require_api_key] = lambda: k

    try:
        # Lifespan must NOT crash even when embedder.load() raises
        with TestClient(app) as client:
            assert client.get("/healthz").status_code == 200
            rz = client.get("/readyz")
            assert rz.status_code == 503
            assert rz.json()["checks"]["embedder"] == "not_loaded"

            # Proxy requests still succeed normally (MISS -> upstream), semantic cache inactive
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "hello"}],
                    "temperature": 0.0,
                },
            )
            assert resp.status_code == 200
            assert resp.headers["X-GW-Cache"] == "MISS"
            assert resp.json()["choices"][0]["message"]["content"] == "served-without-semantic"
    finally:
        await http_client.aclose()
