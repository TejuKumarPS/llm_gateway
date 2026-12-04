"""Integration tests against real Redis Stack for exact cache, TTL, isolation, and LRU."""

import asyncio
import uuid

import httpx
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import Settings
from app.db.log_writer import RequestLogWriter
from app.main import create_app
from app.pipeline.cache import (
    EXACT_CACHE_LRU_KEY,
    ExactCache,
    build_exact_cache_hash,
    exact_cache_redis_key,
)
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


async def test_real_redis_exact_cache_hit_miss_bypass_ttl_and_isolation(
    real_redis: Redis,
) -> None:
    redis = real_redis
    ns1 = f"integ-ns1-{uuid.uuid4().hex[:8]}"
    ns2 = f"integ-ns2-{uuid.uuid4().hex[:8]}"

    key1 = AuthenticatedKey(
        id=uuid.uuid4(),
        name="cache-k1",
        key_prefix="gw_live_ck1",
        rpm_limit=100,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace=ns1,
        is_active=True,
    )
    key2 = AuthenticatedKey(
        id=uuid.uuid4(),
        name="cache-k2",
        key_prefix="gw_live_ck2",
        rpm_limit=100,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace=ns2,
        is_active=True,
    )
    active_key = [key1]

    mock_app = create_mock_app(MockSettings(output_tokens=5))
    upstream_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="cache-integ-admin-secret",
            cache_ttl_seconds=3600,
        ),
        http_client=upstream_client,
        redis_client=redis,
        log_writer=RequestLogWriter(None),
    )
    app.dependency_overrides[require_api_key] = lambda: active_key[0]

    req_payload = {
        "model": "fast",
        "messages": [{"role": "user", "content": "exact redis integration prompt"}],
        "temperature": 0.0,
    }
    hash1 = build_exact_cache_hash(
        cache_namespace=ns1,
        model_alias="fast",
        messages=req_payload["messages"],  # type: ignore[arg-type]
        raw_payload=req_payload,
    )
    hash2 = build_exact_cache_hash(
        cache_namespace=ns2,
        model_alias="fast",
        messages=req_payload["messages"],  # type: ignore[arg-type]
        raw_payload=req_payload,
    )
    rkey1 = exact_cache_redis_key(hash1)
    rkey2 = exact_cache_redis_key(hash2)

    try:
        await redis.delete(rkey1, rkey2)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as client:
            # 1. Key 1 MISS -> populates Redis with TTL <= 3600
            r1 = await client.post("/v1/chat/completions", json=req_payload)
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"

            ttl1 = await redis.ttl(rkey1)
            assert 0 < ttl1 <= 3600

            # 2. Key 1 streaming HIT-EXACT -> replayed as SSE
            r1_stream = await client.post(
                "/v1/chat/completions",
                json={**req_payload, "stream": True},
            )
            assert r1_stream.status_code == 200
            assert r1_stream.headers["X-GW-Cache"] == "HIT-EXACT"
            assert r1_stream.headers["X-GW-Provider"] == "cache"
            assert "data: [DONE]" in r1_stream.text

            # 3. Key 2 (different namespace) -> MISS (isolated!)
            active_key[0] = key2
            r2 = await client.post("/v1/chat/completions", json=req_payload)
            assert r2.status_code == 200
            assert r2.headers["X-GW-Cache"] == "MISS"

            # 4. Bypass header -> BYPASS
            r_bypass = await client.post(
                "/v1/chat/completions",
                json=req_payload,
                headers={"X-GW-Cache": "bypass"},
            )
            assert r_bypass.status_code == 200
            assert r_bypass.headers["X-GW-Cache"] == "BYPASS"
    finally:
        await upstream_client.aclose()


async def test_real_redis_exact_cache_lru_eviction(real_redis: Redis) -> None:
    """Verify max_entries triggers LRU (not FIFO) eviction in real Redis Stack."""
    redis = real_redis
    cache = ExactCache(ttl_seconds=120, max_entries=3)
    hashes = [f"lru-test-{uuid.uuid4().hex[:12]}-{i}" for i in range(4)]

    def _resp(idx: int) -> dict[str, object]:
        return {
            "id": f"c-{idx}",
            "object": "chat.completion",
            "created": 1,
            "model": "mock-small",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"val-{idx}"},
                    "finish_reason": "stop",
                }
            ],
        }

    # Insert 0, 1, 2 (spaced slightly so Redis TIME scores differ strictly)
    for i in range(3):
        assert await cache.set(redis, hashes[i], _resp(i)) is True
        await asyncio.sleep(0.01)

    # Touch 0 via get() so 1 becomes least-recently-used!
    hit0 = await cache.get(redis, hashes[0])
    assert hit0 is not None and hit0["id"] == "c-0"
    await asyncio.sleep(0.01)

    # Insert 3 -> must evict 1 (LRU), keeping 0, 2, 3
    assert await cache.set(redis, hashes[3], _resp(3)) is True

    assert await cache.get(redis, hashes[1]) is None
    assert await redis.exists(exact_cache_redis_key(hashes[1])) == 0
    assert (await cache.get(redis, hashes[0]))["id"] == "c-0"  # type: ignore[index]
    assert (await cache.get(redis, hashes[2]))["id"] == "c-2"  # type: ignore[index]
    assert (await cache.get(redis, hashes[3]))["id"] == "c-3"  # type: ignore[index]


async def test_real_redis_ttl_expiry_cleans_lru_zset_on_get_and_set(
    real_redis: Redis,
) -> None:
    """Verify TTL-expired entries are removed from gw:cache:exact:lru on both get() and set()."""
    redis = real_redis
    cache = ExactCache(ttl_seconds=1, max_entries=100)
    h_read = f"ttl-read-{uuid.uuid4().hex[:12]}"
    h_unread = f"ttl-unread-{uuid.uuid4().hex[:12]}"
    h_fresh = f"ttl-fresh-{uuid.uuid4().hex[:12]}"

    def _resp(tag: str) -> dict[str, object]:
        return {
            "id": f"c-{tag}",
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

    assert await cache.set(redis, h_read, _resp("read")) is True
    assert await cache.set(redis, h_unread, _resp("unread")) is True
    assert await redis.zscore(EXACT_CACHE_LRU_KEY, h_read) is not None
    assert await redis.zscore(EXACT_CACHE_LRU_KEY, h_unread) is not None

    # Wait past the 1s TTL so Redis expires both string keys
    await asyncio.sleep(1.25)
    assert await redis.exists(exact_cache_redis_key(h_read)) == 0
    assert await redis.exists(exact_cache_redis_key(h_unread)) == 0

    # 1. Reading an expired entry triggers ZREM in CACHE_GET_LUA
    assert await cache.get(redis, h_read) is None
    assert await redis.zscore(EXACT_CACHE_LRU_KEY, h_read) is None

    # 2. Writing a fresh entry triggers ZREMRANGEBYSCORE in CACHE_SET_LUA,
    # sweeping the never-read expired entry h_unread out of the LRU ZSET
    assert await cache.set(redis, h_fresh, _resp("fresh")) is True
    assert await redis.zscore(EXACT_CACHE_LRU_KEY, h_unread) is None
    assert await redis.zcard(EXACT_CACHE_LRU_KEY) == 1
    assert await redis.zscore(EXACT_CACHE_LRU_KEY, h_fresh) is not None


async def test_real_redis_concurrent_parallel_writes_enforce_atomic_max_entries(
    real_redis: Redis,
) -> None:
    """Parallel concurrent sets must keep ZSET size and live keys <= max_entries."""
    redis = real_redis
    max_entries = 5
    cache = ExactCache(ttl_seconds=120, max_entries=max_entries)
    hashes = [f"conc-{uuid.uuid4().hex[:12]}-{i:02d}" for i in range(25)]

    def _resp(idx: int) -> dict[str, object]:
        return {
            "id": f"c-conc-{idx}",
            "object": "chat.completion",
            "created": 1,
            "model": "mock-small",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"v-{idx}"},
                    "finish_reason": "stop",
                }
            ],
        }

    results = await asyncio.gather(
        *(cache.set(redis, h, _resp(i)) for i, h in enumerate(hashes))
    )
    assert all(results)

    lru_members = set(await redis.zrange(EXACT_CACHE_LRU_KEY, 0, -1))
    live_hashes = {
        h for h in hashes if await redis.exists(exact_cache_redis_key(h)) == 1
    }
    assert len(lru_members) == max_entries
    assert len(live_hashes) == max_entries
    assert lru_members == live_hashes
