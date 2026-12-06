"""Integration tests for Alembic migrations, Postgres api_keys, and Redis auth cache."""

import asyncio
import os
import uuid

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from redis.asyncio import Redis
from sqlalchemy import text

from app.core.auth import auth_cache_key, hash_api_key
from app.core.config import Settings
from app.db.session import create_db_engine_and_sessionmaker
from app.main import create_app
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


async def _postgres_available(db_url: str) -> bool:
    engine, _ = create_db_engine_and_sessionmaker(db_url)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
    finally:
        await engine.dispose()


async def test_postgres_alembic_and_auth_lifecycle(
    real_redis: Redis,
    test_redis_url: str,
) -> None:
    db_url = os.environ.get(
        "DATABASE_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5433/llm_gateway",
    )

    if not await _postgres_available(db_url):
        pytest.skip("Postgres is not reachable on localhost")

    # Run Alembic upgrade head against real Postgres (off the active asyncio loop)
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    await asyncio.to_thread(command.upgrade, alembic_cfg, "head")

    settings = Settings(
        _env_file=None,
        database_url=db_url,
        redis_url=test_redis_url,
        admin_token="integration-admin-secret",
    )
    mock_app = create_mock_app(MockSettings(output_tokens=4))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(settings=settings, http_client=http_client)
    admin_headers = {"Authorization": "Bearer integration-admin-secret"}

    created_id: str | None = None
    key_hash_val: str | None = None
    try:
        with TestClient(app) as client:
            create_resp = client.post(
                "/admin/keys",
                json={"name": f"integ-{uuid.uuid4().hex[:8]}", "rpm_limit": 50},
                headers=admin_headers,
            )
            assert create_resp.status_code == 201
            body = create_resp.json()
            assert body["semantic_cache_enabled"] is None
            created_id = body["id"]
            raw_key = body["key"]
            key_hash_val = hash_api_key(raw_key)

            # Verify DB has hashed key only and nullable semantic_cache_enabled defaults to NULL
            engine, _ = create_db_engine_and_sessionmaker(db_url)
            try:
                async with engine.connect() as conn:
                    row = (
                        await conn.execute(
                            text(
                                "SELECT key_hash, key_prefix, semantic_cache_enabled "
                                "FROM api_keys WHERE id = :id"
                            ),
                            {"id": uuid.UUID(created_id)},
                        )
                    ).one()
                    assert row.key_hash == key_hash_val
                    assert row.key_prefix == raw_key[:16]
                    assert row.semantic_cache_enabled is None
            finally:
                await engine.dispose()

            # Valid client request succeeds & caches in Redis
            chat_resp = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert chat_resp.status_code == 200

            ttl = await real_redis.ttl(auth_cache_key(key_hash_val))
            assert 0 < ttl <= 60

            # Revoke key -> Redis cache deleted & next client call returns 403
            del_resp = client.delete(f"/admin/keys/{created_id}", headers=admin_headers)
            assert del_resp.status_code == 200
            assert del_resp.json()["is_active"] is False

            disabled_resp = client.get(
                "/v1/models",
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert disabled_resp.status_code == 403
            assert disabled_resp.json()["error"]["code"] == "key_disabled"
    finally:
        # Clean up test row from real DB (Redis db 15 is flushed by real_redis fixture)
        if created_id is not None:
            engine, _ = create_db_engine_and_sessionmaker(db_url)
            try:
                async with engine.begin() as conn:
                    await conn.execute(
                        text("DELETE FROM api_keys WHERE id = :id"),
                        {"id": uuid.UUID(created_id)},
                    )
            finally:
                await engine.dispose()
        await http_client.aclose()

    # Verify migration 0003 leaves pre-existing rows with semantic_cache_enabled = NULL (disabled)
    legacy_id = uuid.uuid4()
    engine, _ = create_db_engine_and_sessionmaker(db_url)
    try:
        await asyncio.to_thread(command.downgrade, alembic_cfg, "0002_create_request_logs")
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO api_keys (id, name, key_hash, key_prefix, rpm_limit, "
                    "tpm_limit, is_active) VALUES (:id, :name, :hash, :prefix, 60, 100000, true)"
                ),
                {
                    "id": legacy_id,
                    "name": "pre-0003-legacy",
                    "hash": hash_api_key("gw_live_legacy_" + legacy_id.hex),
                    "prefix": "gw_live_legacy_0",
                },
            )
        await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
        async with engine.connect() as conn:
            migrated = (
                await conn.execute(
                    text("SELECT semantic_cache_enabled FROM api_keys WHERE id = :id"),
                    {"id": legacy_id},
                )
            ).one()
            assert migrated.semantic_cache_enabled is None
    finally:
        await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
        async with engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM api_keys WHERE id = :id"),
                {"id": legacy_id},
            )
        await engine.dispose()
