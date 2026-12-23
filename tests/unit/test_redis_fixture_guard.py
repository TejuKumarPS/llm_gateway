"""Unit tests for the `TEST_REDIS_URL` FLUSHDB safety guard (no real Redis touched)."""

import pytest

from tests import conftest


def test_validate_test_redis_url_accepts_safe_local_and_ci_hosts() -> None:
    assert conftest.validate_test_redis_url("redis://localhost:6379/15") == ("localhost", 15)
    assert conftest.validate_test_redis_url("redis://127.0.0.1:6379/1") == ("127.0.0.1", 1)
    assert conftest.validate_test_redis_url("redis://redis:6379/15") == ("redis", 15)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "redis://localhost:6379/0",
        "redis://localhost:6379",
        "redis://localhost:6379/?db=0",
        "redis://127.0.0.1:6379/0",
        "redis://prod-redis.example.com:6379/15",
        "redis://10.0.0.42:6379/15",
        "redis://localhost:6379/notanint",
    ],
)
def test_flush_guard_fails_and_never_touches_redis(unsafe_url: str) -> None:
    def _must_not_connect(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Redis client must never be constructed for an unsafe URL")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(conftest.SyncRedis, "from_url", _must_not_connect)
        with pytest.raises(pytest.fail.Exception, match="Refusing to run FLUSHDB"):
            conftest._flush_test_redis_sync(unsafe_url)


async def test_open_flushed_test_redis_fails_on_unsafe_url_and_skips_with_reason_when_down(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _must_not_connect(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Async Redis client must never be constructed for an unsafe URL")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(conftest.Redis, "from_url", _must_not_connect)
        with pytest.raises(pytest.fail.Exception, match="database number must not be 0"):
            async for _ in conftest.open_flushed_test_redis("redis://localhost:6379/0"):
                pass

    closed = False

    class _UnreachableAsyncRedis:
        async def ping(self) -> None:
            raise ConnectionError("connection refused")

        async def flushdb(self) -> None:
            raise AssertionError("flushdb must not run when ping fails")

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(conftest.Redis, "from_url", lambda *_a, **_kw: _UnreachableAsyncRedis())
        with pytest.raises(pytest.skip.Exception, match="Redis is not reachable"):
            async for _ in conftest.open_flushed_test_redis("redis://localhost:6379/15"):
                pass

    assert closed is True
    out = capsys.readouterr().out
    assert "Skipping test: Redis is not reachable at redis://localhost:6379/15" in out


def test_validate_test_search_index_accepts_only_test_only_names() -> None:
    conftest.validate_test_search_index("idx:gw_sem_test_abc123", "gw:cache:sem:test:abc123:")


@pytest.mark.parametrize(
    ("index_name", "key_prefix"),
    [
        ("idx:gw_sem_cache", "gw:cache:sem:test:abc:"),
        ("idx:gw_sem_test_abc", "gw:cache:sem:"),
        ("idx:other_index", "gw:cache:sem:test:abc:"),
        ("idx:gw_sem_test_abc", "other:prefix:"),
    ],
)
async def test_drop_test_search_index_refuses_prod_and_never_touches_redis(
    index_name: str,
    key_prefix: str,
) -> None:
    class _ForbiddenFTClient:
        def ft(self, *_args: object) -> object:
            raise AssertionError("Redis .ft() must never be called for non-test or prod names")

        async def delete(self, *_args: object) -> int:
            raise AssertionError("Redis .delete() must never be called for non-test or prod names")

    with pytest.raises(pytest.fail.Exception, match=r"Refusing to run FT\.DROPINDEX DD"):
        await conftest.drop_test_search_index(
            _ForbiddenFTClient(),  # type: ignore[arg-type]
            index_name,
            key_prefix,
        )


def test_validate_test_database_url_accepts_safe_test_db() -> None:
    assert conftest.validate_test_database_url(
        "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway_test",
        database_url="postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway",
    ) == ("localhost", "llm_gateway_test")


@pytest.mark.parametrize(
    ("bad_test_url", "dev_url", "match"),
    [
        (
            "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway",
            "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway",
            "equals DATABASE_URL",
        ),
        (
            "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway_custom",
            "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway_custom",
            "equals DATABASE_URL",
        ),
        (
            "postgresql+asyncpg://postgres:postgres@localhost:5433/postgres",
            "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway",
            "dedicated test database",
        ),
        (
            "postgresql+asyncpg://postgres:postgres@prod-pg.example.com:5432/llm_gateway_test",
            "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway",
            "not an allowed local/CI host",
        ),
    ],
)
def test_validate_test_database_url_refuses_dev_or_unsafe_targets(
    bad_test_url: str,
    dev_url: str,
    match: str,
) -> None:
    with pytest.raises(conftest.UnsafeTestDatabaseURLError, match=match):
        conftest.validate_test_database_url(bad_test_url, database_url=dev_url)

