"""Shared pytest fixtures: isolated Redis (db 15) and isolated Postgres (`TEST_DATABASE_URL`)."""

import asyncio
import contextlib
import os
import re
import uuid
from collections.abc import AsyncIterator, Iterator
from urllib.parse import parse_qs, urlparse, urlunparse

import pytest
from alembic import command
from alembic.config import Config
from redis import Redis as SyncRedis
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

DEFAULT_TEST_REDIS_URL = "redis://localhost:6379/15"
ALLOWED_TEST_REDIS_HOSTS = frozenset({"localhost", "127.0.0.1", "redis"})
DEFAULT_TEST_DATABASE_URL = "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway_test"
DEFAULT_DEV_DATABASE_URL = "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway"
ALLOWED_TEST_PG_HOSTS = frozenset({"localhost", "127.0.0.1", "postgres"})
FORBIDDEN_TEST_PG_DBS = frozenset({"llm_gateway", "postgres"})
_PG_DB_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PRODUCTION_SEMANTIC_INDEX_NAMES = frozenset({"idx:gw_sem_cache"})
PRODUCTION_SEMANTIC_KEY_PREFIXES = frozenset({"gw:cache:sem:"})
TEST_SEMANTIC_INDEX_PREFIX = "idx:gw_sem_test_"
TEST_SEMANTIC_KEY_PREFIX = "gw:cache:sem:test:"
_REACHABLE_CACHE: dict[str, bool] = {}


class UnsafeTestRedisURLError(ValueError):
    """Raised when `TEST_REDIS_URL` is unsafe to flush with `FLUSHDB`."""


class UnsafeTestDatabaseURLError(ValueError):
    """Raised when `TEST_DATABASE_URL` matches `DATABASE_URL` or targets a non-test DB."""


class UnsafeTestSearchIndexError(ValueError):
    """Raised when `FT.DROPINDEX DD` targets a production or non-test index/prefix."""


def get_test_database_url() -> str:
    """Return the dedicated Postgres URL for tests (`TEST_DATABASE_URL`)."""
    return os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)


def validate_test_database_url(
    test_db_url: str,
    *,
    database_url: str | None = None,
) -> tuple[str, str]:
    """Refuse if `TEST_DATABASE_URL` equals `DATABASE_URL` or points to a non-test DB."""
    if not test_db_url or not test_db_url.strip():
        raise UnsafeTestDatabaseURLError("TEST_DATABASE_URL must not be empty.")
    dev_url = database_url if database_url is not None else os.environ.get("DATABASE_URL")
    if dev_url and test_db_url.strip() == dev_url.strip():
        raise UnsafeTestDatabaseURLError(
            f"Refusing to run Postgres integration tests: TEST_DATABASE_URL ({test_db_url!r}) "
            f"equals DATABASE_URL ({dev_url!r}). Use a dedicated test DB such as /llm_gateway_test."
        )
    if test_db_url.strip() == DEFAULT_DEV_DATABASE_URL:
        raise UnsafeTestDatabaseURLError(
            f"Refusing to run Postgres integration tests against development URL {test_db_url!r}."
        )
    parsed = urlparse(test_db_url)
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_TEST_PG_HOSTS:
        allowed = ", ".join(sorted(ALLOWED_TEST_PG_HOSTS))
        raise UnsafeTestDatabaseURLError(
            f"Refusing to run Postgres tests on TEST_DATABASE_URL={test_db_url!r}: "
            f"host {host!r} is not an allowed local/CI host ({allowed})."
        )
    db_name = parsed.path.lstrip("/").split("/", 1)[0]
    if not db_name or not _PG_DB_NAME_RE.fullmatch(db_name):
        raise UnsafeTestDatabaseURLError(
            f"Refusing to run Postgres tests on TEST_DATABASE_URL={test_db_url!r}: "
            f"invalid database name {db_name!r}."
        )
    if db_name in FORBIDDEN_TEST_PG_DBS:
        raise UnsafeTestDatabaseURLError(
            f"Refusing to run Postgres tests on database {db_name!r}: "
            f"must use a dedicated test database (for example 'llm_gateway_test')."
        )
    return host, db_name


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


async def _prepare_test_postgres_db(test_db_url: str) -> str | None:
    """Create the test database if missing and verify connectivity; return skip reason or None."""
    _host, db_name = validate_test_database_url(test_db_url)
    parsed = urlparse(test_db_url)
    admin_url = urlunparse(parsed._replace(path="/postgres", query=""))
    admin_engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT", pool_pre_ping=True)
    try:
        async with admin_engine.connect() as conn:
            exists = (
                await conn.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :db"),
                    {"db": db_name},
                )
            ).scalar_one_or_none()
            if exists is None:
                await conn.execute(text(f'CREATE DATABASE "{db_name}"'))
        return None
    except Exception as exc:
        return f"Skipping test: Postgres is not reachable at {test_db_url} ({exc})"
    finally:
        await admin_engine.dispose()


@pytest.fixture(scope="session")
def _migrated_test_db() -> str | None:
    """Session-scoped fixture ensuring `TEST_DATABASE_URL` exists and is migrated to `head`."""
    db_url = get_test_database_url()
    try:
        validate_test_database_url(db_url)
    except UnsafeTestDatabaseURLError as exc:
        pytest.fail(str(exc), pytrace=False)

    skip_reason = asyncio.run(_prepare_test_postgres_db(db_url))
    if skip_reason is not None:
        return None

    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")
    return db_url


@pytest.fixture
def test_db_url(_migrated_test_db: str | None) -> str:
    """Return migrated isolated `TEST_DATABASE_URL`, skipping if Postgres is unreachable."""
    if _migrated_test_db is None:
        reason = f"Postgres is not reachable at {get_test_database_url()}"
        print(f"Skipping test: {reason}")
        pytest.skip(reason)
    return _migrated_test_db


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
