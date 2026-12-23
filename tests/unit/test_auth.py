"""Unit tests for API key generation, bearer auth, Redis auth caching, and /admin/keys."""

import hashlib
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.auth import (
    AUTH_CACHE_TTL_SECONDS,
    AuthenticatedKey,
    auth_cache_key,
    generate_api_key,
    hash_api_key,
)
from app.core.config import Settings
from app.db.models import APIKey
from app.db.session import get_db_session
from app.main import create_app
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


class FakeRedis:
    """Minimal async Redis double supporting get/set/delete for auth cache tests."""

    def __init__(self) -> None:
        self.store: dict[str, tuple[str, int | None]] = {}
        self.get_calls = 0

    async def get(self, key: str) -> str | None:
        self.get_calls += 1
        entry = self.store.get(key)
        return entry[0] if entry is not None else None

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.store[key] = (value, ex)
        return True

    async def delete(self, *keys: str) -> int:
        deleted = 0
        for key in keys:
            if key in self.store:
                del self.store[key]
                deleted += 1
        return deleted

    async def eval(
        self, _script: str, numkeys: int, *_args: object
    ) -> list[int]:
        if int(numkeys) == 2:
            rpm_cap = int(_args[2])  # type: ignore[arg-type]
            tpm_cap = int(_args[4])  # type: ignore[arg-type]
            return [
                1,
                max(0, rpm_cap - 1),
                0,
                9_999_999_999,
                max(0, tpm_cap - 10),
                0,
                9_999_999_999,
                0,
            ]
        return [max(0, int(_args[1]) - 1), 9_999_999_999]  # type: ignore[arg-type]

    async def aclose(self) -> None:
        return None


class _FakeScalarResult:
    def __init__(self, rows: list[APIKey]) -> None:
        self._rows = rows

    def scalar_one_or_none(self) -> APIKey | None:
        return self._rows[0] if self._rows else None

    def scalars(self) -> "_FakeScalarResult":
        return self

    def all(self) -> list[APIKey]:
        return list(self._rows)


class FakeAsyncSession:
    """Minimal async SQLAlchemy session double backed by an in-memory dict."""

    def __init__(self, db: dict[uuid.UUID, APIKey], counters: dict[str, int]) -> None:
        self._db = db
        self._counters = counters

    def add(self, obj: APIKey) -> None:
        if obj.id is None:
            obj.id = uuid.uuid4()
        if obj.created_at is None:
            obj.created_at = datetime.now(UTC)
        self._db[obj.id] = obj

    def add_all(self, _objs: list[Any]) -> None:
        return None

    async def commit(self) -> None:
        return None

    async def refresh(self, _obj: APIKey) -> None:
        return None

    async def execute(self, statement: Any) -> _FakeScalarResult:
        self._counters["queries"] += 1
        # Inspect SQLAlchemy binary expression (`where(col == val)`) if present.
        criteria = getattr(statement, "_where_criteria", ())
        rows = list(self._db.values())
        for expr in criteria:
            col_name = getattr(expr.left, "name", None)
            target_val = getattr(expr.right, "value", None)
            if col_name is not None:
                rows = [r for r in rows if getattr(r, col_name) == target_val]
        rows.sort(key=lambda r: r.created_at, reverse=True)
        return _FakeScalarResult(rows)

    async def __aenter__(self) -> "FakeAsyncSession":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None


class FakeSessionFactory:
    def __init__(self) -> None:
        self.db: dict[uuid.UUID, APIKey] = {}
        self.counters = {"queries": 0}

    def __call__(self) -> FakeAsyncSession:
        return FakeAsyncSession(self.db, self.counters)


def _make_auth_test_app() -> tuple[Any, FakeSessionFactory, FakeRedis, httpx.AsyncClient]:
    mock_app = create_mock_app(MockSettings(output_tokens=4))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    session_factory = FakeSessionFactory()
    fake_redis = FakeRedis()
    settings = Settings(_env_file=None, admin_token="top-secret-admin")
    app = create_app(
        settings=settings,
        http_client=http_client,
        session_factory=session_factory,  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
    )

    async def _override_db_session() -> Any:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db_session
    return app, session_factory, fake_redis, http_client


def test_generate_api_key_format_and_sha256() -> None:
    raw1, hash1, prefix1 = generate_api_key()
    raw2, hash2, _ = generate_api_key()

    assert raw1.startswith("gw_live_")
    assert len(raw1) > 40
    assert raw1 != raw2
    assert hash1 != hash2
    assert hash1 == hashlib.sha256(raw1.encode("utf-8")).hexdigest()
    assert len(hash1) == 64
    assert prefix1 == raw1[:16]


def test_authenticated_key_cache_roundtrip() -> None:
    row = APIKey(
        id=uuid.uuid4(),
        name="svc",
        key_hash="a" * 64,
        key_prefix="gw_live_abcd1234",
        rpm_limit=120,
        tpm_limit=50_000,
        daily_budget_usd=Decimal("12.500000"),
        cache_namespace=None,
        is_active=True,
    )
    auth_key = AuthenticatedKey.from_orm(row)
    assert auth_key.cache_namespace == str(row.id)
    restored = AuthenticatedKey.from_cache_json(auth_key.to_cache_json())
    assert restored == auth_key


async def test_admin_endpoints_require_admin_token_and_manage_keys() -> None:
    app, sf, fake_redis, http_client = _make_auth_test_app()
    admin_headers = {"Authorization": "Bearer top-secret-admin"}

    try:
        with TestClient(app) as client:
            # Unauthorized admin access -> 401
            assert client.get("/admin/keys").status_code == 401
            assert (
                client.post(
                    "/admin/keys",
                    json={"name": "k"},
                    headers={"Authorization": "Bearer wrong-token"},
                ).status_code
                == 401
            )

            # Create key -> 201 with raw key shown once
            created = client.post(
                "/admin/keys",
                json={
                    "name": "app-dev",
                    "rpm_limit": 100,
                    "tpm_limit": 200_000,
                    "daily_budget_usd": 5.5,
                },
                headers=admin_headers,
            )
            assert created.status_code == 201
            created_body = created.json()
            raw_key = created_body["key"]
            key_id = created_body["id"]
            assert raw_key.startswith("gw_live_")
            assert created_body["key_prefix"] == raw_key[:16]
            assert created_body["rpm_limit"] == 100
            assert created_body["daily_budget_usd"] == 5.5

            # DB stores only hash, never raw key
            stored = sf.db[uuid.UUID(key_id)]
            assert stored.key_hash == hash_api_key(raw_key)
            assert stored.key_hash != raw_key

            # List keys -> prefix only, no secret key or key_hash
            listed = client.get("/admin/keys", headers=admin_headers)
            assert listed.status_code == 200
            items = listed.json()
            assert len(items) == 1
            assert "key" not in items[0]
            assert "key_hash" not in items[0]
            assert items[0]["key_prefix"] == raw_key[:16]

            # Seed cache entry, then PATCH limits -> updates & invalidates cache
            fake_redis.store[auth_cache_key(stored.key_hash)] = ("cached", 60)
            patched = client.patch(
                f"/admin/keys/{key_id}",
                json={"rpm_limit": 250, "daily_budget_usd": None},
                headers=admin_headers,
            )
            assert patched.status_code == 200
            assert patched.json()["rpm_limit"] == 250
            assert patched.json()["daily_budget_usd"] is None
            assert auth_cache_key(stored.key_hash) not in fake_redis.store

            # DELETE revokes key & invalidates cache
            fake_redis.store[auth_cache_key(stored.key_hash)] = ("cached", 60)
            revoked = client.delete(f"/admin/keys/{key_id}", headers=admin_headers)
            assert revoked.status_code == 200
            assert revoked.json()["is_active"] is False
            assert auth_cache_key(stored.key_hash) not in fake_redis.store

            # Non-existent key -> 404
            missing = client.delete(f"/admin/keys/{uuid.uuid4()}", headers=admin_headers)
            assert missing.status_code == 404
    finally:
        await http_client.aclose()


async def test_client_bearer_auth_and_redis_cache() -> None:
    app, sf, fake_redis, http_client = _make_auth_test_app()
    admin_headers = {"Authorization": "Bearer top-secret-admin"}

    try:
        with TestClient(app) as client:
            # 1. Missing or invalid key -> 401 on both /v1/models and /v1/chat/completions
            assert client.get("/v1/models").status_code == 401
            assert (
                client.get("/v1/models", headers={"Authorization": "Basic abc"}).status_code
                == 401
            )
            assert (
                client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"Authorization": "Bearer gw_live_does_not_exist"},
                ).status_code
                == 401
            )

            # 2. Issue valid key
            created = client.post(
                "/admin/keys",
                json={"name": "client-1"},
                headers=admin_headers,
            ).json()
            raw_key = created["key"]
            key_id = created["id"]
            client_headers = {"Authorization": f"Bearer {raw_key}"}

            # First client call queries DB and populates Redis cache with TTL 60s
            sf.counters["queries"] = 0
            r1 = client.get("/v1/models", headers=client_headers)
            assert r1.status_code == 200
            assert sf.counters["queries"] == 1
            cached_entry = fake_redis.store.get(auth_cache_key(hash_api_key(raw_key)))
            assert cached_entry is not None
            assert cached_entry[1] == AUTH_CACHE_TTL_SECONDS

            # Second client call uses Redis cache -> 0 DB queries!
            r2 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                headers=client_headers,
            )
            assert r2.status_code == 200
            assert sf.counters["queries"] == 1

            # 3. Revoke key -> 403 key_disabled on subsequent requests
            del_resp = client.delete(f"/admin/keys/{key_id}", headers=admin_headers)
            assert del_resp.status_code == 200

            r3 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                headers=client_headers,
            )
            assert r3.status_code == 403
            assert r3.json()["error"]["code"] == "key_disabled"
            assert client.get("/v1/models", headers=client_headers).status_code == 403
    finally:
        await http_client.aclose()


class DownRedis:
    """Async Redis double simulating a down Redis server."""

    async def get(self, _key: str) -> str | None:
        raise RedisConnectionError("Connection refused")

    async def set(self, _key: str, _value: str, ex: int | None = None) -> bool:
        raise RedisConnectionError("Connection refused")

    async def delete(self, *_keys: str) -> int:
        raise RedisConnectionError("Connection refused")

    async def eval(self, *_args: object) -> list[int]:
        raise RedisConnectionError("Connection refused")

    async def aclose(self) -> None:
        return None


async def test_client_auth_falls_back_to_postgres_when_redis_is_down(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mock_app = create_mock_app(MockSettings(output_tokens=4))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    session_factory = FakeSessionFactory()
    down_redis = DownRedis()
    settings = Settings(_env_file=None, admin_token="top-secret-admin")
    app = create_app(
        settings=settings,
        http_client=http_client,
        session_factory=session_factory,  # type: ignore[arg-type]
        redis_client=down_redis,  # type: ignore[arg-type]
    )

    async def _override_db_session() -> Any:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db_session
    admin_headers = {"Authorization": "Bearer top-secret-admin"}

    try:
        with TestClient(app) as client:
            created = client.post(
                "/admin/keys",
                json={"name": "fallback-client"},
                headers=admin_headers,
            ).json()
            raw_key = created["key"]
            key_id = created["id"]
            client_headers = {"Authorization": f"Bearer {raw_key}"}

            # Valid key succeeds via Postgres fallback even with Redis down
            ok_resp = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                headers=client_headers,
            )
            assert ok_resp.status_code == 200

            # Invalid key still rejected with 401 (auth is never skipped)
            bad_resp = client.get(
                "/v1/models",
                headers={"Authorization": "Bearer gw_live_invalid_fallback"},
            )
            assert bad_resp.status_code == 401

            # Revoking succeeds even with Redis down, and subsequent request gets 403
            del_resp = client.delete(f"/admin/keys/{key_id}", headers=admin_headers)
            assert del_resp.status_code == 200
            disabled_resp = client.get("/v1/models", headers=client_headers)
            assert disabled_resp.status_code == 403

        logs_text = capsys.readouterr().out
        assert raw_key not in logs_text
        assert "top-secret-admin" not in logs_text
        assert "Authorization" not in logs_text
    finally:
        await http_client.aclose()


class _SwitchableSessionFactory:
    """Session factory switching between working in-memory FakeAsyncSession, failure, and hang."""

    def __init__(self, inner: FakeSessionFactory) -> None:
        self.inner = inner
        self.mode: str = "ok"  # "ok" | "fail_enter" | "fail_exec" | "hang_enter" | "hang_exec"
        self.exc_factory: Any = None
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        outer = self

        def _make_exc(default_msg: str) -> BaseException:
            if outer.exc_factory is not None:
                return outer.exc_factory()
            return ConnectionRefusedError(default_msg)

        class _SessionCM:
            def __init__(self) -> None:
                self._inner_cm = outer.inner() if outer.mode == "ok" else None
                self._inner_session: Any = None

            async def __aenter__(self) -> Any:
                if outer.mode == "fail_enter":
                    raise _make_exc("postgres connection refused")
                if outer.mode == "hang_enter":
                    import asyncio

                    await asyncio.Future()
                if outer.mode in {"fail_exec", "hang_exec"}:
                    return self
                assert self._inner_cm is not None
                self._inner_session = await self._inner_cm.__aenter__()
                return self._inner_session

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                if self._inner_cm is not None:
                    await self._inner_cm.__aexit__(exc_type, exc, tb)

            def add(self, _obj: Any) -> None:
                return None

            async def execute(self, *_args: object) -> Any:
                if outer.mode == "fail_exec":
                    raise _make_exc("postgres connection lost")
                if outer.mode == "hang_exec":
                    import asyncio

                    await asyncio.Future()
                return None

            async def commit(self) -> None:
                if outer.mode == "fail_exec":
                    raise _make_exc("postgres commit failed")
                if outer.mode == "hang_exec":
                    import asyncio

                    await asyncio.Future()

            async def refresh(self, _obj: Any) -> None:
                return None

        return _SessionCM()


class _ReadyFakeRedis(FakeRedis):
    async def ping(self) -> bool:
        return True


def test_db_unavailable_failing_session_returns_503_while_cached_keys_work(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.db.log_writer import RequestLogWriter
    from app.metrics import GatewayMetrics

    fake_redis = _ReadyFakeRedis()
    switch_sf = _SwitchableSessionFactory(FakeSessionFactory())
    metrics = GatewayMetrics()
    settings = Settings(
        _env_file=None,
        admin_token="db-outage-admin-secret",
        db_connect_timeout_seconds=1.0,
        db_fail_backoff_seconds=0.0,
        semantic_cache_enabled=False,
    )
    app = create_app(
        settings=settings,
        session_factory=switch_sf,  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        metrics=metrics,
    )
    admin_headers = {"Authorization": "Bearer db-outage-admin-secret"}

    with TestClient(app) as client:
        # Create two keys while DB is healthy; warm-cache only k1 in Redis
        k1 = client.post("/admin/keys", json={"name": "cached"}, headers=admin_headers).json()
        k2 = client.post("/admin/keys", json={"name": "uncached"}, headers=admin_headers).json()
        assert (
            client.get("/v1/models", headers={"Authorization": f"Bearer {k1['key']}"}).status_code
            == 200
        )

        # Postgres goes down (connect error)
        switch_sf.mode = "fail_enter"
        _ = capsys.readouterr()

        # 1. Cached key still works even with Postgres down
        cached_ok = client.get("/v1/models", headers={"Authorization": f"Bearer {k1['key']}"})
        assert cached_ok.status_code == 200

        # 2. Uncached valid key & invalid key both fail closed with 503 service_unavailable
        for raw in (k2["key"], "gw_live_unknown_while_db_down"):
            r = client.get("/v1/models", headers={"Authorization": f"Bearer {raw}"})
            assert r.status_code == 503
            assert r.headers.get("Retry-After") is not None
            body = r.json()
            assert body == {
                "error": {
                    "message": "Database temporarily unavailable",
                    "type": "service_unavailable_error",
                    "code": "service_unavailable",
                    "param": None,
                }
            }

        # 3. Admin endpoints return 503 OpenAI error envelope + Retry-After (never 500)
        for method, path, payload in [
            ("GET", "/admin/keys", None),
            ("POST", "/admin/keys", {"name": "fail-create"}),
            ("GET", "/admin/usage", None),
        ]:
            resp = client.request(method, path, json=payload, headers=admin_headers)
            assert resp.status_code == 503
            assert resp.headers.get("Retry-After") is not None
            assert resp.json()["error"]["code"] == "service_unavailable"
            assert resp.json()["error"]["type"] == "service_unavailable_error"

        # 4. /readyz returns 503 + Retry-After with postgres=unavailable
        rz = client.get("/readyz")
        assert rz.status_code == 503
        assert rz.headers.get("Retry-After") is not None
        assert rz.json()["checks"]["postgres"] == "unavailable"

        # 5. Concise warning logs without traceback spam + bounded metrics
        out = capsys.readouterr().out
        assert "postgres_unavailable" in out
        assert "Traceback" not in out

        auth_errs = metrics.db_errors_total.labels(component="auth", reason="connect_error")
        admin_errs = metrics.db_errors_total.labels(component="admin", reason="connect_error")
        readyz_errs = metrics.db_errors_total.labels(component="readyz", reason="connect_error")
        assert auth_errs._value.get() == 2
        assert admin_errs._value.get() == 3
        assert readyz_errs._value.get() == 1


@pytest.mark.parametrize("hang_mode", ["hang_enter", "hang_exec"])
def test_db_unavailable_hanging_session_returns_503_within_connect_timeout(
    hang_mode: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import time

    from app.db.log_writer import RequestLogWriter
    from app.metrics import GatewayMetrics

    fake_redis = _ReadyFakeRedis()
    switch_sf = _SwitchableSessionFactory(FakeSessionFactory())
    switch_sf.mode = hang_mode
    metrics = GatewayMetrics()
    settings = Settings(
        _env_file=None,
        admin_token="hang-test-admin-secret",
        db_connect_timeout_seconds=0.05,
        db_command_timeout_seconds=0.05,
        db_fail_backoff_seconds=0.0,
        semantic_cache_enabled=False,
    )
    app = create_app(
        settings=settings,
        session_factory=switch_sf,  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        metrics=metrics,
    )
    admin_headers = {"Authorization": "Bearer hang-test-admin-secret"}

    with TestClient(app) as client:
        _ = capsys.readouterr()
        t0 = time.monotonic()
        r_auth = client.get("/v1/models", headers={"Authorization": "Bearer gw_live_hung"})
        r_admin = client.get("/admin/keys", headers=admin_headers)
        r_ready = client.get("/readyz")
        elapsed = time.monotonic() - t0

        assert elapsed < 1.0
        for resp in (r_auth, r_admin):
            assert resp.status_code == 503
            assert resp.headers.get("Retry-After") is not None
            assert resp.json()["error"]["code"] == "service_unavailable"
        assert r_ready.status_code == 503
        assert r_ready.headers.get("Retry-After") is not None
        assert r_ready.json()["checks"]["postgres"] == "unavailable"

        out = capsys.readouterr().out
        assert "postgres_unavailable" in out
        assert "Traceback" not in out
        assert (
            metrics.db_errors_total.labels(component="auth", reason="timeout")._value.get() == 1
        )
        assert (
            metrics.db_errors_total.labels(component="admin", reason="timeout")._value.get() == 1
        )
        assert (
            metrics.db_errors_total.labels(component="readyz", reason="timeout")._value.get() == 1
        )


def test_db_fail_backoff_skips_db_immediately_and_recovers_after_window() -> None:
    from app.core.redis_backoff import DatabaseBackoff
    from app.db.log_writer import RequestLogWriter
    from app.metrics import GatewayMetrics

    now = 100.0
    fake_redis = _ReadyFakeRedis()
    switch_sf = _SwitchableSessionFactory(FakeSessionFactory())
    metrics = GatewayMetrics()
    db_backoff = DatabaseBackoff(backoff_seconds=5.0, clock=lambda: now)
    settings = Settings(
        _env_file=None,
        admin_token="backoff-admin-secret",
        db_connect_timeout_seconds=1.0,
        db_fail_backoff_seconds=5.0,
        semantic_cache_enabled=False,
    )
    app = create_app(
        settings=settings,
        session_factory=switch_sf,  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        metrics=metrics,
        db_backoff=db_backoff,
    )
    admin_headers = {"Authorization": "Bearer backoff-admin-secret"}

    with TestClient(app) as client:
        k_cached = client.post(
            "/admin/keys", json={"name": "backoff-cached"}, headers=admin_headers
        ).json()
        k_uncached = client.post(
            "/admin/keys", json={"name": "backoff-uncached"}, headers=admin_headers
        ).json()
        # Populate Redis cache for k_cached only
        assert (
            client.get(
                "/v1/models", headers={"Authorization": f"Bearer {k_cached['key']}"}
            ).status_code
            == 200
        )

        # Reset call counter then pause/fail Postgres
        switch_sf.calls = 0
        switch_sf.mode = "fail_exec"

        # 1st uncached failure hits Postgres once and opens the 5s backoff window
        first_fail = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {k_uncached['key']}"}
        )
        assert first_fail.status_code == 503
        assert first_fail.json()["error"]["code"] == "service_unavailable"
        assert first_fail.headers.get("Retry-After") == "5"
        assert switch_sf.calls == 1

        # Subsequent uncached requests during backoff do NOT touch DB and increment skipped metric
        now = 101.2
        skip_1 = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {k_uncached['key']}"}
        )
        skip_2 = client.get(
            "/v1/models", headers={"Authorization": "Bearer gw_live_still_skipped"}
        )
        assert skip_1.status_code == 503
        assert skip_2.status_code == 503
        assert skip_1.headers.get("Retry-After") == "4"
        assert switch_sf.calls == 1  # DB untouched!
        assert metrics.db_backoff_skipped_total.labels(component="auth")._value.get() == 2

        # Redis-cached key still works throughout the backoff window without touching DB
        cached_resp = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {k_cached['key']}"}
        )
        assert cached_resp.status_code == 200
        assert switch_sf.calls == 1

        # Backoff expires and Postgres recovers -> uncached key queries DB and succeeds
        now = 105.0
        switch_sf.mode = "ok"
        recovered = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {k_uncached['key']}"}
        )
        assert recovered.status_code == 200
        assert switch_sf.calls == 2

        # Invalid uncached key after recovery returns 401 cleanly
        bad = client.get("/v1/models", headers={"Authorization": "Bearer gw_live_invalid_now"})
        assert bad.status_code == 401
        assert switch_sf.calls == 3


def test_db_error_narrowing_maps_real_db_errors_to_503_and_keeps_runtime_error_500(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from asyncpg import exceptions as asyncpg_exceptions
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from app.core.redis_backoff import DatabaseBackoff
    from app.db.log_writer import RequestLogWriter
    from app.metrics import GatewayMetrics

    fake_redis = _ReadyFakeRedis()
    switch_sf = _SwitchableSessionFactory(FakeSessionFactory())
    metrics = GatewayMetrics()
    db_backoff = DatabaseBackoff(backoff_seconds=5.0)
    settings = Settings(
        _env_file=None,
        admin_token="narrowing-admin-secret",
        db_connect_timeout_seconds=1.0,
        db_fail_backoff_seconds=5.0,
        semantic_cache_enabled=False,
    )
    app = create_app(
        settings=settings,
        session_factory=switch_sf,  # type: ignore[arg-type]
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        metrics=metrics,
        db_backoff=db_backoff,
    )
    admin_headers = {"Authorization": "Bearer narrowing-admin-secret"}
    auth_headers = {"Authorization": "Bearer gw_live_uncached_narrowing"}

    with TestClient(app, raise_server_exceptions=False) as client:
        # 1. Real SQLAlchemy & asyncpg transient DB errors map to 503 service_unavailable
        transient_factories = [
            lambda: asyncpg_exceptions.CannotConnectNowError("pg starting up"),
            lambda: OperationalError("SELECT 1", {}, ConnectionRefusedError("conn refused")),
            lambda: asyncpg_exceptions.QueryCanceledError("statement timeout"),
        ]
        for factory in transient_factories:
            db_backoff.record_success()
            switch_sf.mode = "fail_exec"
            switch_sf.exc_factory = factory
            _ = capsys.readouterr()

            r_admin = client.get("/admin/keys", headers=admin_headers)
            r_auth = client.get("/v1/models", headers=auth_headers)
            r_ready = client.get("/readyz")

            assert r_admin.status_code == 503
            assert r_admin.json()["error"]["code"] == "service_unavailable"
            assert r_auth.status_code == 503
            assert r_auth.json()["error"]["code"] == "service_unavailable"
            assert r_ready.status_code == 503
            assert r_ready.json()["checks"]["postgres"] == "unavailable"
            assert "Traceback" not in capsys.readouterr().out

        # 2. Non-transient programming errors (RuntimeError, ProgrammingError) stay 500 + traceback
        db_backoff.record_success()
        for mode in ("fail_enter", "fail_exec"):
            for bug_factory in (
                lambda: RuntimeError("unexpected programming bug"),
                lambda: ProgrammingError("SELECT 1", {}, ValueError("bad sql syntax")),
            ):
                switch_sf.mode = mode
                switch_sf.exc_factory = bug_factory
                _ = capsys.readouterr()

                r_admin_500 = client.get("/admin/keys", headers=admin_headers)
                r_auth_500 = client.get("/v1/models", headers=auth_headers)
                r_ready_500 = client.get("/readyz")

                for resp in (r_admin_500, r_auth_500, r_ready_500):
                    assert resp.status_code == 500
                    assert resp.json()["error"]["code"] == "internal_error"

                out = capsys.readouterr().out
                assert "unhandled_exception" in out
                assert "Traceback" in out
                assert not db_backoff.should_skip()


