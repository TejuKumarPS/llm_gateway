"""Shared pytest fixtures, including isolated real-Redis test DB (db 15) setup/teardown."""

import os
from collections.abc import AsyncIterator, Iterator
from urllib.parse import parse_qs, urlparse

import pytest
from redis import Redis as SyncRedis
from redis.asyncio import Redis

DEFAULT_TEST_REDIS_URL = "redis://localhost:6379/15"
ALLOWED_TEST_REDIS_HOSTS = frozenset({"localhost", "127.0.0.1", "redis"})
_REACHABLE_CACHE: dict[str, bool] = {}


class UnsafeTestRedisURLError(ValueError):
    """Raised when `TEST_REDIS_URL` is unsafe to flush with `FLUSHDB`."""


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
    """Route any implicit Settings().redis_url lookup to `TEST_REDIS_URL` and flush db."""
    _require_safe_test_redis_url(test_redis_url)
    monkeypatch.setenv("REDIS_URL", test_redis_url)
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
