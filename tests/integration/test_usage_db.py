"""Integration tests for Alembic 0002 request_logs, async log flushing, and GET /admin/usage."""

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient
from redis.asyncio import Redis
from sqlalchemy import text

from app.core.config import Settings, load_pricing_config
from app.db.log_writer import DroppedLogsCounter, RequestLogWriter, make_log_entry
from app.db.session import create_db_engine_and_sessionmaker
from app.main import create_app
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


async def test_postgres_request_logs_flush_and_admin_usage_report(
    real_redis: Redis,
    test_redis_url: str,
    test_db_url: str,
) -> None:
    del real_redis
    db_url = test_db_url

    # Verify request_logs table and spec indexes exist in dedicated test DB
    engine, _ = create_db_engine_and_sessionmaker(db_url)
    try:
        async with engine.connect() as conn:
            indexes = (
                await conn.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = 'public' AND tablename = 'request_logs'"
                    )
                )
            ).scalars().all()
            assert "ix_request_logs_ts" in indexes
            assert "ix_request_logs_api_key_id_ts" in indexes
    finally:
        await engine.dispose()

    settings = Settings(
        _env_file=None,
        database_url=db_url,
        redis_url=test_redis_url,
        admin_token="usage-integ-admin-secret",
    )
    pricing = load_pricing_config("config/pricing.yaml")
    mock_app = create_mock_app(MockSettings(output_tokens=10))
    http_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))
    app = create_app(settings=settings, pricing_config=pricing, http_client=http_client)
    admin_headers = {"Authorization": "Bearer usage-integ-admin-secret"}

    created_key_ids: list[str] = []
    window_start = datetime.now(UTC) - timedelta(seconds=1)
    try:
        with TestClient(app) as client:
            k1 = client.post(
                "/admin/keys",
                json={"name": f"usage-k1-{uuid.uuid4().hex[:6]}", "rpm_limit": 0, "tpm_limit": 0},
                headers=admin_headers,
            ).json()
            k2 = client.post(
                "/admin/keys",
                json={"name": f"usage-k2-{uuid.uuid4().hex[:6]}", "rpm_limit": 0, "tpm_limit": 0},
                headers=admin_headers,
            ).json()
            created_key_ids.extend([k1["id"], k2["id"]])

            # Key 1, call 1: non-streaming `fast` (mock-small): prompt=2 words, completion=10
            r1 = client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "hello world"}]},
                headers={"Authorization": f"Bearer {k1['key']}"},
            )
            assert r1.status_code == 200

            # Key 1, call 2: streaming `fast` (mock-small) without include_usage:
            # prompt=3 words, completion=10 (injected & stripped -> tokens_estimated=False)
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "stream three words"}],
                    "stream": True,
                },
                headers={"Authorization": f"Bearer {k1['key']}"},
            )
            assert r2.status_code == 200
            assert '"usage"' not in r2.text

            # Key 2, call 1: non-streaming `strong` (mock-large): prompt=4 words, completion=10
            r3 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "strong",
                    "messages": [{"role": "user", "content": "one two three four"}],
                },
                headers={"Authorization": f"Bearer {k2['key']}"},
            )
            assert r3.status_code == 200

        # Exiting TestClient runs lifespan shutdown -> RequestLogWriter.stop() flushes all rows.
        window_end = datetime.now(UTC) + timedelta(seconds=1)

        # Hand-computed totals
        c1 = pricing.compute_cost_usd("mock-small", 2, 10)
        c2 = pricing.compute_cost_usd("mock-small", 3, 10)
        c3 = pricing.compute_cost_usd("mock-large", 4, 10)
        expected_k1_cost = float((c1 + c2).quantize(Decimal("0.0000000001")))
        expected_k2_cost = float(c3.quantize(Decimal("0.0000000001")))
        expected_total_cost = float((c1 + c2 + c3).quantize(Decimal("0.0000000001")))

        with TestClient(app) as client:
            usage_all = client.get(
                "/admin/usage",
                params={
                    "from": window_start.isoformat(),
                    "to": window_end.isoformat(),
                },
                headers=admin_headers,
            )
            assert usage_all.status_code == 200
            body = usage_all.json()

            assert body["totals"]["requests"] == 3
            assert body["totals"]["prompt_tokens"] == 9
            assert body["totals"]["completion_tokens"] == 30
            assert body["totals"]["total_tokens"] == 39
            assert body["totals"]["cost_usd"] == pytest.approx(expected_total_cost, rel=1e-9)
            assert body["totals"]["cache_hits"] == 0
            assert body["totals"]["cache_hit_ratio"] == 0.0

            by_key = {row["api_key_id"]: row for row in body["by_key"]}
            assert set(by_key.keys()) == {k1["id"], k2["id"]}
            assert by_key[k1["id"]]["requests"] == 2
            assert by_key[k1["id"]]["prompt_tokens"] == 5
            assert by_key[k1["id"]]["completion_tokens"] == 20
            assert by_key[k1["id"]]["cost_usd"] == pytest.approx(expected_k1_cost, rel=1e-9)

            assert by_key[k2["id"]]["requests"] == 1
            assert by_key[k2["id"]]["prompt_tokens"] == 4
            assert by_key[k2["id"]]["completion_tokens"] == 10
            assert by_key[k2["id"]]["cost_usd"] == pytest.approx(expected_k2_cost, rel=1e-9)

            # Query per-key via key_id for both created keys
            usage_k2 = client.get(
                "/admin/usage",
                params={
                    "key_id": k2["id"],
                    "from": window_start.isoformat(),
                    "to": window_end.isoformat(),
                },
                headers=admin_headers,
            )
            assert usage_k2.status_code == 200
            k2_body = usage_k2.json()
            assert k2_body["totals"]["requests"] == 1
            assert k2_body["totals"]["total_tokens"] == 14
            assert k2_body["totals"]["cost_usd"] == pytest.approx(expected_k2_cost, rel=1e-9)

            by_model = {row["model"]: row for row in body["by_model"]}
            assert by_model["mock-small"]["requests"] == 2
            assert by_model["mock-small"]["prompt_tokens"] == 5
            assert by_model["mock-small"]["completion_tokens"] == 20
            assert by_model["mock-small"]["cost_usd"] == pytest.approx(expected_k1_cost, rel=1e-9)

            assert by_model["mock-large"]["requests"] == 1
            assert by_model["mock-large"]["prompt_tokens"] == 4
            assert by_model["mock-large"]["completion_tokens"] == 10
            assert by_model["mock-large"]["cost_usd"] == pytest.approx(expected_k2_cost, rel=1e-9)

            # Filter by single key_id
            usage_k1 = client.get(
                "/admin/usage",
                params={
                    "key_id": k1["id"],
                    "from": window_start.isoformat(),
                    "to": window_end.isoformat(),
                },
                headers=admin_headers,
            )
            assert usage_k1.status_code == 200
            k1_body = usage_k1.json()
            assert k1_body["totals"]["requests"] == 2
            assert k1_body["totals"]["total_tokens"] == 25
            assert k1_body["totals"]["cost_usd"] == pytest.approx(expected_k1_cost, rel=1e-9)

            # Future window returns zero rows
            future = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
            usage_empty = client.get(
                "/admin/usage",
                params={"from": future},
                headers=admin_headers,
            )
            assert usage_empty.status_code == 200
            assert usage_empty.json()["totals"]["requests"] == 0

        # Verify ts is timezone-aware UTC and [from, to) is inclusive start, exclusive end
        engine_check, _ = create_db_engine_and_sessionmaker(db_url)
        try:
            async with engine_check.connect() as conn:
                rows = (
                    await conn.execute(
                        text(
                            "SELECT ts, attempted_candidates FROM request_logs "
                            "WHERE api_key_id IN (:k1, :k2) ORDER BY ts ASC"
                        ),
                        {"k1": uuid.UUID(k1["id"]), "k2": uuid.UUID(k2["id"])},
                    )
                ).all()
                assert len(rows) == 3
                for row in rows:
                    assert row.ts.tzinfo is not None
                    assert row.ts.utcoffset() == timedelta(0)
                    assert row.attempted_candidates == 1
                t_first = rows[0].ts
                t_third = rows[2].ts
        finally:
            await engine_check.dispose()

        with TestClient(app) as client:
            # [t_first, t_third) must include row 1 and row 2, and EXCLUDE row 3 (ts == to)
            half_open = client.get(
                "/admin/usage",
                params={
                    "from": t_first.isoformat(),
                    "to": t_third.isoformat(),
                },
                headers=admin_headers,
            )
            assert half_open.status_code == 200
            assert half_open.json()["totals"]["requests"] == 2
    finally:
        engine, _ = create_db_engine_and_sessionmaker(db_url)
        try:
            async with engine.begin() as conn:
                for kid in created_key_ids:
                    await conn.execute(
                        text("DELETE FROM request_logs WHERE api_key_id = :id"),
                        {"id": uuid.UUID(kid)},
                    )
                    await conn.execute(
                        text("DELETE FROM api_keys WHERE id = :id"),
                        {"id": uuid.UUID(kid)},
                    )
        finally:
            await engine.dispose()
        await http_client.aclose()


async def test_postgres_log_writer_on_conflict_do_nothing_deduplicates_duplicate_batch(
    test_db_url: str,
) -> None:
    engine, session_factory = create_db_engine_and_sessionmaker(test_db_url)
    failed_counter = DroppedLogsCounter()
    writer = RequestLogWriter(
        session_factory,
        batch_size=10,
        failed_writes_counter=failed_counter,
    )
    id1 = uuid.uuid4()
    id2 = uuid.uuid4()
    batch = [
        make_log_entry(
            request_id=str(id1),
            api_key_id=None,
            requested_model="fast",
            resolved_provider="mock",
            resolved_model="mock-small",
            route_reason="direct",
            cache_status="MISS",
            status_code=200,
            stream=False,
            prompt_tokens=5,
            completion_tokens=7,
            tokens_estimated=False,
            cost_usd=Decimal("0"),
            latency_ms=1.5,
        ),
        make_log_entry(
            request_id=str(id2),
            api_key_id=None,
            requested_model="fast",
            resolved_provider="mock",
            resolved_model="mock-small",
            route_reason="direct",
            cache_status="MISS",
            status_code=200,
            stream=False,
            prompt_tokens=6,
            completion_tokens=8,
            tokens_estimated=False,
            cost_usd=Decimal("0"),
            latency_ms=2.5,
        ),
    ]
    try:
        # Write the identical batch twice (simulating replay after mid-commit cancellation)
        await writer._write_batch(batch)
        await writer._write_batch(batch)
        assert failed_counter.value == 0

        async with engine.connect() as conn:
            rows = (
                await conn.execute(
                    text("SELECT id FROM request_logs WHERE id IN (:id1, :id2) ORDER BY id"),
                    {"id1": id1, "id2": id2},
                )
            ).all()
            assert {row.id for row in rows} == {id1, id2}
            assert len(rows) == 2
    finally:
        async with engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM request_logs WHERE id IN (:id1, :id2)"),
                {"id1": id1, "id2": id2},
            )
        await engine.dispose()
