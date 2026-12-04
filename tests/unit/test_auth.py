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
