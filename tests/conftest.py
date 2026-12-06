"""Shared pytest fixtures, including isolated real-Redis test DB (db 15) setup/teardown."""

import contextlib
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from urllib.parse import parse_qs, urlparse, urlunparse

import pytest
from redis import Redis as SyncRedis
from redis.asyncio import Redis

DEFAULT_TEST_REDIS_URL = "redis://localhost:6379/15"
ALLOWED_TEST_REDIS_HOSTS = frozenset({"localhost", "127.0.0.1", "redis"})
PRODUCTION_SEMANTIC_INDEX_NAMES = frozenset({"idx:gw_sem_cache"})
PRODUCTION_SEMANTIC_KEY_PREFIXES = frozenset({"gw:cache:sem:"})
TEST_SEMANTIC_INDEX_PREFIX = "idx:gw_sem_test_"
TEST_SEMANTIC_KEY_PREFIX = "gw:cache:sem:test:"
_REACHABLE_CACHE: dict[str, bool] = {}


class UnsafeTestRedisURLError(ValueError):
    """Raised when `TEST_REDIS_URL` is unsafe to flush with `FLUSHDB`."""


class UnsafeTestSearchIndexError(ValueError):
    """Raised when `FT.DROPINDEX DD` targets a production or non-test index/prefix."""


def get_test_redis_url() -> str:
    """Return the dedicated Redis URL for tests (`TEST_REDIS_URL`, default db 15)."""
    return os.environ.get("TEST_REDIS_URL", DEFAULT_TEST_REDIS_URL)


def validate_test_redis_url(redis_url: str) -> tuple[str, int]:
    """Ensure `TEST_REDIS_URL` targets a non-zero DB on a local/CI host before `FLUSHDB`."""
    parsed = urlparse(redis_url)
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_TEST_REDIS_HOSTS:
        allowed = ", ".join(sorted(ALLOWED_TEST_REDIS_HOSTS))
        raise UnsafeTestRedisURLError(
            f"Refusing to run FLUSHDB on TEST_REDIS_URL={redis_url!r}: "
            f"host {host!r} is not an allowed local/CI host ({allowed})."
        )

    raw_db: str | None = None
    path_part = parsed.path.lstrip("/")
    if path_part:
        raw_db = path_part.split("/", 1)[0]
    else:
        query_db = parse_qs(parsed.query).get("db")
        if query_db:
            raw_db = query_db[0]

    db_num = 0
    if raw_db is not None:
        try:
            db_num = int(raw_db)
        except ValueError as exc:
            raise UnsafeTestRedisURLError(
                f"Refusing to run FLUSHDB on TEST_REDIS_URL={redis_url!r}: "
                f"invalid Redis database number {raw_db!r}."
            ) from exc

    if db_num <= 0:
        raise UnsafeTestRedisURLError(
            f"Refusing to run FLUSHDB on TEST_REDIS_URL={redis_url!r}: "
            f"database number must not be 0 (got {db_num}); use a dedicated test DB such as /15."
        )

    return host, db_num


def _require_safe_test_redis_url(redis_url: str) -> None:
    try:
        validate_test_redis_url(redis_url)
    except UnsafeTestRedisURLError as exc:
        pytest.fail(str(exc), pytrace=False)


def _is_redis_reachable_sync(redis_url: str) -> bool:
    cached = _REACHABLE_CACHE.get(redis_url)
    if cached is not None:
        return cached
    client = SyncRedis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=0.5,
        socket_timeout=0.5,
    )
    try:
        client.ping()
        _REACHABLE_CACHE[redis_url] = True
        return True
    except Exception:
        _REACHABLE_CACHE[redis_url] = False
        return False
    finally:
        client.close()


def _flush_test_redis_sync(redis_url: str) -> None:
    _require_safe_test_redis_url(redis_url)
    if not _is_redis_reachable_sync(redis_url):
        return
    client = SyncRedis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=0.5,
        socket_timeout=1.0,
    )
    try:
        client.flushdb()
    finally:
        client.close()


@pytest.fixture
def test_redis_url() -> str:
    """Dedicated Redis connection URL for tests (configurable via `TEST_REDIS_URL`)."""
    return get_test_redis_url()


@pytest.fixture(autouse=True)
def _isolate_test_redis_env(
    monkeypatch: pytest.MonkeyPatch, test_redis_url: str
) -> Iterator[None]:
    """Route Settings().redis_url to `TEST_REDIS_URL`, flush db, and keep fake embedder default."""
    _require_safe_test_redis_url(test_redis_url)
    monkeypatch.setenv("REDIS_URL", test_redis_url)
    monkeypatch.setenv("SEMANTIC_EMBEDDER_BACKEND", "fake")
    _flush_test_redis_sync(test_redis_url)
    try:
        yield
    finally:
        _flush_test_redis_sync(test_redis_url)


async def open_flushed_test_redis(redis_url: str) -> AsyncIterator[Redis]:
    """Validate safety guard, connect to test Redis (or skip with reason), and flush."""
    _require_safe_test_redis_url(redis_url)
    client = Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.0)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        reason = f"Skipping test: Redis is not reachable at {redis_url} ({exc})"
        print(reason)
        pytest.skip(reason)

    await client.flushdb()
    try:
        yield client
    finally:
        await client.flushdb()
        await client.aclose()


@pytest.fixture
async def real_redis(test_redis_url: str) -> AsyncIterator[Redis]:
    """Provide an async Redis client bound to `TEST_REDIS_URL` and flushed before/after use."""
    async for client in open_flushed_test_redis(test_redis_url):
        yield client


def validate_test_search_index(index_name: str, key_prefix: str) -> None:
    """Ensure `FT.DROPINDEX DD` never targets the production semantic index or key prefix."""
    if index_name in PRODUCTION_SEMANTIC_INDEX_NAMES:
        raise UnsafeTestSearchIndexError(
            f"Refusing to run FT.DROPINDEX DD on production index {index_name!r}."
        )
    if key_prefix in PRODUCTION_SEMANTIC_KEY_PREFIXES:
        raise UnsafeTestSearchIndexError(
            f"Refusing to run FT.DROPINDEX DD with production key prefix {key_prefix!r}."
        )
    if not index_name.startswith(TEST_SEMANTIC_INDEX_PREFIX):
        raise UnsafeTestSearchIndexError(
            f"Refusing to run FT.DROPINDEX DD on non-test index {index_name!r}: "
            f"must start with {TEST_SEMANTIC_INDEX_PREFIX!r}."
        )
    if not key_prefix.startswith(TEST_SEMANTIC_KEY_PREFIX):
        raise UnsafeTestSearchIndexError(
            f"Refusing to run FT.DROPINDEX DD with non-test prefix {key_prefix!r}: "
            f"must start with {TEST_SEMANTIC_KEY_PREFIX!r}."
        )


async def drop_test_search_index(client: Redis, index_name: str, key_prefix: str) -> None:
    """Validate test-only names and safely run `FT.DROPINDEX ... DD` + remove LRU ZSET."""
    try:
        validate_test_search_index(index_name, key_prefix)
    except UnsafeTestSearchIndexError as exc:
        pytest.fail(str(exc), pytrace=False)

    with contextlib.suppress(Exception):
        await client.ft(index_name).dropindex(delete_documents=True)
    with contextlib.suppress(Exception):
        await client.delete(f"gw:sem_lru:{index_name}")


@pytest.fixture
async def real_redis_search(test_redis_url: str) -> AsyncIterator[tuple[Redis, str, str]]:
    """Provide a DB-0 Redis Stack client + isolated unique index/prefix for RediSearch HNSW.

    RediSearch indexes only operate on logical DB 0 in Redis Stack; this fixture NEVER runs
    FLUSHDB on DB 0 and cleans up solely its per-test index via guarded `FT.DROPINDEX ... DD`.
    """
    parsed = urlparse(test_redis_url)
    search_url = urlunparse(parsed._replace(path="/0", query=""))
    client = Redis.from_url(search_url, decode_responses=True, socket_connect_timeout=1.0)
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        reason = f"Skipping test: Redis Stack is not reachable at {search_url} ({exc})"
        print(reason)
        pytest.skip(reason)

    suffix = uuid.uuid4().hex[:10]
    index_name = f"{TEST_SEMANTIC_INDEX_PREFIX}{suffix}"
    key_prefix = f"{TEST_SEMANTIC_KEY_PREFIX}{suffix}:"
    validate_test_search_index(index_name, key_prefix)
    try:
        yield client, index_name, key_prefix
    finally:
        await drop_test_search_index(client, index_name, key_prefix)
        await client.aclose()
