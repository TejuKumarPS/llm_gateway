"""Integration tests for semantic cache against real Redis Stack HNSW + optional slow ML test."""

import asyncio
import math
import os
import struct
import uuid

import httpx
import pytest
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import Settings
from app.db.log_writer import RequestLogWriter
from app.main import create_app
from app.pipeline.cache import (
    EXACT_CACHE_LRU_KEY,
    build_exact_cache_hash,
    exact_cache_redis_key,
)
from app.pipeline.semantic_cache import (
    DEFAULT_SEMANTIC_DIM,
    DeterministicFakeEmbedder,
    SemanticCache,
    SentenceTransformerEmbedder,
)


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
        name=f"sem-integ-{namespace}",
        key_prefix="gw_live_semint",
        rpm_limit=100,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace=namespace,
        is_active=True,
        semantic_cache_enabled=semantic_cache_enabled,
    )


async def test_real_redis_stack_hnsw_semantic_cache_end_to_end(
    real_redis_search: tuple[Redis, str, str],
) -> None:
    """Verify real RediSearch HNSW cosine KNN, idempotent index creation, and isolation."""
    redis0, index_name, key_prefix = real_redis_search

    embedder = DeterministicFakeEmbedder(
        vector_map={
            "what is redis vector search": _unit_vec(0.0),
            "explain redis vector search": _unit_vec(math.acos(0.95)),
            "unrelated question": _unit_vec(math.acos(0.80)),
        },
        loaded=False,
    )
    sem_cache = SemanticCache(
        embedder=embedder,
        threshold=0.92,
        ttl_seconds=300,
        index_name=index_name,
        key_prefix=key_prefix,
    )

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-hnsw-{calls}",
                "object": "chat.completion",
                "created": 42,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"hnsw-ans-{calls}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
            },
        )

    upstream_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=Settings(_env_file=None, admin_token="sem-integ-admin-secret", debug=True),
        http_client=upstream_client,
        redis_client=redis0,
        log_writer=RequestLogWriter(None),
        semantic_cache=sem_cache,
    )
    run_id = uuid.uuid4().hex[:10]
    ns1 = f"sem-ns-1-{run_id}"
    ns2 = f"sem-ns-2-{run_id}"
    k1 = _key("00000000-0000-0000-0000-000000000901", ns1)
    k2 = _key("00000000-0000-0000-0000-000000000902", ns2)
    active = [k1]
    app.dependency_overrides[require_api_key] = lambda: active[0]

    seed_payload = {
        "model": "fast",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "what is redis vector search"},
        ],
        "temperature": 0.0,
    }
    seed_exact_hash = build_exact_cache_hash(
        cache_namespace=ns1,
        model_alias="fast",
        messages=seed_payload["messages"],  # type: ignore[arg-type]
        raw_payload=seed_payload,
    )

    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway.test",
            ) as client,
        ):
            # Index creation must be idempotent if called again
            assert await sem_cache.ensure_index(redis0) is True

            # 1. Seed semantic entry
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "what is redis vector search"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"

            # 2. Paraphrase (cos=0.95 >= 0.92), same namespace + context -> HIT-SEMANTIC
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "explain redis vector search"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200
            assert r2.headers["X-GW-Cache"] == "HIT-SEMANTIC"
            assert r2.headers["X-GW-Provider"] == "cache"
            assert 0.94 <= float(r2.headers["X-GW-Similarity"]) <= 0.96
            assert calls == 1

            # 3. Multi-turn with same last user text -> MISS (context_hash differs)
            r_multi = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello"},
                        {"role": "user", "content": "explain redis vector search"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_multi.headers["X-GW-Cache"] == "MISS"
            assert calls == 2

            # 4. Different namespace -> MISS
            active[0] = k2
            r_ns2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "explain redis vector search"},
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_ns2.headers["X-GW-Cache"] == "MISS"
            assert calls == 3
    finally:
        await redis0.delete(exact_cache_redis_key(seed_exact_hash))
        await redis0.zrem(EXACT_CACHE_LRU_KEY, seed_exact_hash)
        await upstream_client.aclose()


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1",
    reason="Set RUN_SLOW=1 to run the real all-MiniLM-L6-v2 embedding test",
)
async def test_real_all_minilm_l6_v2_embeddings_and_cosine_separation() -> None:
    """Verify real `all-MiniLM-L6-v2` loads on CPU and produces valid normalized cosine scores."""
    embedder = SentenceTransformerEmbedder(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        max_input_tokens=256,
        max_concurrency=2,
    )
    assert embedder.is_loaded is False
    await asyncio.to_thread(embedder.load)
    assert embedder.is_loaded is True

    v_a = await embedder.embed_async("What is the capital of France?")
    v_b = await embedder.embed_async("Which city is the capital of France?")
    v_c = await embedder.embed_async("How do I bake a chocolate layer cake from scratch?")

    def _dot(b1: bytes, b2: bytes) -> float:
        x = struct.unpack("<384f", b1)
        y = struct.unpack("<384f", b2)
        return sum(a * b for a, b in zip(x, y, strict=True))

    sim_paraphrase = _dot(v_a, v_b)
    sim_unrelated = _dot(v_a, v_c)
    assert sim_paraphrase > 0.85
    assert sim_unrelated < 0.30


async def test_real_redis_stack_semantic_cache_ttl_and_lru_eviction(
    real_redis_search: tuple[Redis, str, str],
) -> None:
    """Verify semantic entries carry TTL and evict LRU when exceeding max_entries in Redis Stack."""
    redis0, index_name, key_prefix = real_redis_search

    vectors = {
        "p0": [1.0, 0.0, 0.0] + [0.0] * (DEFAULT_SEMANTIC_DIM - 3),
        "p1": [0.0, 1.0, 0.0] + [0.0] * (DEFAULT_SEMANTIC_DIM - 3),
        "p2": [0.0, 0.0, 1.0] + [0.0] * (DEFAULT_SEMANTIC_DIM - 3),
        "p3": [0.0, 0.6, 0.8] + [0.0] * (DEFAULT_SEMANTIC_DIM - 3),
    }
    embedder = DeterministicFakeEmbedder(vector_map=vectors, loaded=True)
    sem_cache = SemanticCache(
        embedder=embedder,
        threshold=0.92,
        ttl_seconds=120,
        max_entries=3,
        index_name=index_name,
        key_prefix=key_prefix,
    )
    assert await sem_cache.ensure_index(redis0) is True

    def _resp(tag: str) -> dict[str, object]:
        return {
            "id": f"c-sem-{tag}",
            "object": "chat.completion",
            "created": 1,
            "model": "mock-small",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": tag},
                    "finish_reason": "stop",
                }
            ],
        }

    keys = {
        p: sem_cache.entry_key(
            namespace="ns-lru",
            model_alias="fast",
            context_hash="ctx",
            params_hash="prm",
            last_user_text=p,
        )
        for p in vectors
    }

    for tag in ("p0", "p1", "p2"):
        assert await sem_cache.store(
            redis0,
            namespace="ns-lru",
            model_alias="fast",
            context_hash="ctx",
            params_hash="prm",
            last_user_text=tag,
            response=_resp(tag),
        )
        ttl = await redis0.ttl(keys[tag])
        assert 0 < ttl <= 120
        await asyncio.sleep(0.01)

    # Touch p0 via lookup so p1 becomes least-recently-used
    hit0 = await sem_cache.lookup(
        redis0,
        namespace="ns-lru",
        model_alias="fast",
        context_hash="ctx",
        params_hash="prm",
        last_user_text="p0",
    )
    assert hit0.hit is not None and hit0.hit["id"] == "c-sem-p0"
    await asyncio.sleep(0.01)

    # Insert p3 -> must evict p1 (LRU), keeping p0, p2, p3 (ZCARD == 3)
    assert await sem_cache.store(
        redis0,
        namespace="ns-lru",
        model_alias="fast",
        context_hash="ctx",
        params_hash="prm",
        last_user_text="p3",
        response=_resp("p3"),
    )

    assert await redis0.zcard(sem_cache.lru_key) == 3
    assert await redis0.exists(keys["p1"]) == 0
    assert await redis0.exists(keys["p0"]) == 1
    assert await redis0.exists(keys["p2"]) == 1
    assert await redis0.exists(keys["p3"]) == 1

    miss_p1 = await sem_cache.lookup(
        redis0,
        namespace="ns-lru",
        model_alias="fast",
        context_hash="ctx",
        params_hash="prm",
        last_user_text="p1",
    )
    assert miss_p1.hit is None
