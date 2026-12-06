"""Unit tests for SemanticGuard, guard rejection metrics/logs, and semantic cache opt-in."""

import json
import math
import re
import uuid
from datetime import UTC, datetime

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.admin import APIKeyResponse, CreateKeyRequest, UpdateKeyRequest
from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import Settings
from app.db.log_writer import RequestLogWriter
from app.main import create_app
from app.pipeline.semantic_cache import (
    DEFAULT_SEMANTIC_DIM,
    DeterministicFakeEmbedder,
    SemanticCache,
)
from app.pipeline.semantic_guard import (
    GUARD_REJECTION_REASONS,
    check_semantic_guard,
    extract_risk_features,
)
from tests.unit.test_semantic_cache import _InMemoryVectorSearchRedis


def _unit_vec(angle_rad: float = 0.0, dim: int = DEFAULT_SEMANTIC_DIM) -> list[float]:
    vec = [0.0] * dim
    vec[0] = math.cos(angle_rad)
    vec[1] = math.sin(angle_rad)
    return vec


def _make_key(
    uid: str,
    namespace: str,
    *,
    semantic_cache_enabled: bool | None = None,
) -> AuthenticatedKey:
    return AuthenticatedKey(
        id=uuid.UUID(uid),
        name=f"key-{namespace}",
        key_prefix="gw_live_guard",
        rpm_limit=100,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace=namespace,
        is_active=True,
        semantic_cache_enabled=semantic_cache_enabled,
    )


def _metric_counter_value(metrics_text: str, metric_name: str, reason: str) -> float:
    pattern = re.compile(
        rf'^{re.escape(metric_name)}\{{reason="{re.escape(reason)}"\}}\s+([0-9eE.+\-]+)$',
        re.MULTILINE,
    )
    match = pattern.search(metrics_text)
    return float(match.group(1)) if match else 0.0


@pytest.mark.parametrize(
    ("cached", "query", "expected_reason"),
    [
        # Numbers (digits, decimals, number words)
        ("Summarize the top 3 Python tools", "Summarize the top 5 Python tools", "number_mismatch"),
        ("Configure timeout to 2.5 seconds", "Configure timeout to 3.5 seconds", "number_mismatch"),
        ("List one reason to use indexes", "List two reasons to use indexes", "number_mismatch"),
        ("Retry up to twenty times", "Retry up to thirty times", "number_mismatch"),
        # Negations & exclusions
        ("Should I deploy on Friday?", "Should I not deploy on Friday?", "negation_mismatch"),
        ("Run backups without compression", "Run backups with compression", "negation_mismatch"),
        ("We never store passwords in logs", "We store passwords in logs", "negation_mismatch"),
        ("I cannot connect to Postgres", "I can connect to Postgres", "negation_mismatch"),
        ("Don't enable debug mode in prod", "Enable debug mode in prod", "negation_mismatch"),
        # Opposite-action word pairs (including inflections)
        ("How do I open an account?", "How do I close an account?", "antonym_mismatch"),
        ("How do I enable audit logging?", "How do I disable audit logging?", "antonym_mismatch"),
        (
            "Steps to add a webhook endpoint",
            "Steps to remove a webhook endpoint",
            "antonym_mismatch",
        ),
        (
            "How to increase worker concurrency",
            "How to decrease worker concurrency",
            "antonym_mismatch",
        ),
        (
            "When should you buy index funds?",
            "When should you sell index funds?",
            "antonym_mismatch",
        ),
        (
            "How do I allow traffic on port 443?",
            "How do I block traffic on port 443?",
            "antonym_mismatch",
        ),
        (
            "Command to start the Redis service",
            "Command to stop the Redis service",
            "antonym_mismatch",
        ),
        # Normalized capitalized entities
        ("How does Python handle async IO?", "How does Java handle async IO?", "entity_mismatch"),
        ("Compare TCP and QUIC", "Compare UDP and QUIC", "entity_mismatch"),
        ("Deploy service in AWS", "Deploy service in GCP", "entity_mismatch"),
        # Quoted strings
        ('How do I fix error "ENOENT"?', 'How do I fix error "EACCES"?', "quoted_mismatch"),
        ("Meaning of `cache_miss` header", "Meaning of `cache_hit` header", "quoted_mismatch"),
    ],
)
def test_semantic_guard_rejects_each_risk_category(
    cached: str, query: str, expected_reason: str
) -> None:
    decision = check_semantic_guard(cached, query)
    assert not decision.allowed
    assert decision.reason == expected_reason
    assert decision.reason in GUARD_REJECTION_REASONS


@pytest.mark.parametrize(
    ("cached", "query"),
    [
        ("How do I open an account?", "Can you tell me how to open an account?"),
        ("List top 3 Python tips", "Share the top three Python tips"),
        ("What is the difference between HTTP and HTTPS?", "Compare HTTP and HTTPS"),
        ("Explain how Redis eviction works", "Please describe how Redis eviction works"),
        ('Why does `timeout` trigger "408"?', 'Could you explain why `timeout` triggers "408"?'),
    ],
)
def test_semantic_guard_allows_harmless_paraphrases(cached: str, query: str) -> None:
    decision = check_semantic_guard(cached, query)
    assert decision.allowed
    assert decision.reason is None


def test_extract_risk_features_normalizes_number_words_and_acronyms() -> None:
    f1 = extract_risk_features("List top 3 Redis and HTTP tips")
    f2 = extract_risk_features("Share top three REDIS and http tips")
    assert f1.numbers == f2.numbers == frozenset({"3"})
    assert "redis" in f1.entities
    assert "http" in f1.entities
    assert "list" not in f1.entities
    assert "share" not in f2.entities


async def test_gateway_semantic_guard_rejection_logs_and_increments_metric(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_redis = _InMemoryVectorSearchRedis()
    embedder = DeterministicFakeEmbedder(
        vector_map={
            "How do I open an account?": _unit_vec(0.0),
            "How do I close an account?": _unit_vec(math.acos(0.96)),
        },
        loaded=True,
    )
    sem_cache = SemanticCache(embedder=embedder, threshold=0.92, enabled=True)
    await sem_cache.ensure_index(fake_redis)  # type: ignore[arg-type]

    upstream_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        body = json.loads(req.content)
        prompt = body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "id": f"up-{upstream_calls}",
                "object": "chat.completion",
                "created": 1000 + upstream_calls,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Answer for: {prompt}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="guard-test-admin",
            semantic_cache_enabled=True,
            semantic_cache_default_enabled=False,
        ),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        semantic_cache=sem_cache,
    )
    app.dependency_overrides[require_api_key] = lambda: _make_key(
        "00000000-0000-0000-0000-000000000901",
        "guard-ns",
        semantic_cache_enabled=True,
    )

    try:
        with TestClient(app) as client:
            admin_hdr = {"Authorization": "Bearer guard-test-admin"}
            before = _metric_counter_value(
                client.get("/metrics", headers=admin_hdr).text,
                "gw_semantic_guard_rejected_total",
                "antonym_mismatch",
            )

            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "How do I open an account?"}],
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"

            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "How do I close an account?"}],
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200
            assert r2.headers["X-GW-Cache"] == "MISS"
            assert r2.json()["choices"][0]["message"]["content"] == (
                "Answer for: How do I close an account?"
            )

            after = _metric_counter_value(
                client.get("/metrics", headers=admin_hdr).text,
                "gw_semantic_guard_rejected_total",
                "antonym_mismatch",
            )
    finally:
        await http_client.aclose()

    assert after == before + 1.0
    assert upstream_calls == 2
    captured = capsys.readouterr().out
    guard_events = []
    for line in captured.splitlines():
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if evt.get("event") == "guard_rejected":
            guard_events.append(evt)
    assert len(guard_events) == 1
    assert guard_events[0]["reason"] == "antonym_mismatch"


@pytest.mark.parametrize(
    ("default_enabled", "key_flag", "expect_semantic_hit"),
    [
        (False, None, False),
        (False, False, False),
        (False, True, True),
        (True, False, False),
        (True, None, True),
    ],
)
async def test_semantic_cache_opt_in_default_and_per_key_flag(
    default_enabled: bool,
    key_flag: bool | None,
    expect_semantic_hit: bool,
) -> None:
    fake_redis = _InMemoryVectorSearchRedis()
    embedder = DeterministicFakeEmbedder(
        vector_map={
            "Explain Redis persistence": _unit_vec(0.0),
            "Can you explain Redis persistence?": _unit_vec(math.acos(0.96)),
        },
        loaded=True,
    )
    sem_cache = SemanticCache(embedder=embedder, threshold=0.92, enabled=True)
    await sem_cache.ensure_index(fake_redis)  # type: ignore[arg-type]

    upstream_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        body = json.loads(req.content)
        prompt = body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "id": f"opt-{upstream_calls}",
                "object": "chat.completion",
                "created": 2000 + upstream_calls,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"reply:{prompt}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        settings=Settings(
            _env_file=None,
            admin_token="opt-in-admin-token-16",
            semantic_cache_enabled=True,
            semantic_cache_default_enabled=default_enabled,
        ),
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        semantic_cache=sem_cache,
    )
    app.dependency_overrides[require_api_key] = lambda: _make_key(
        "00000000-0000-0000-0000-000000000902",
        "opt-in-ns",
        semantic_cache_enabled=key_flag,
    )

    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "Explain Redis persistence"}],
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"

            # Exact cache hit always works regardless of semantic opt-in flag
            r_exact = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "Explain Redis persistence"}],
                    "temperature": 0.0,
                },
            )
            assert r_exact.status_code == 200
            assert r_exact.headers["X-GW-Cache"] == "HIT-EXACT"

            r_para = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "user", "content": "Can you explain Redis persistence?"}
                    ],
                    "temperature": 0.0,
                },
            )
            assert r_para.status_code == 200
            if expect_semantic_hit:
                assert r_para.headers["X-GW-Cache"] == "HIT-SEMANTIC"
                assert fake_redis.search_calls == 2  # MISS lookup + HIT-SEMANTIC lookup
            else:
                assert r_para.headers["X-GW-Cache"] == "MISS"
                assert fake_redis.search_calls == 0
    finally:
        await http_client.aclose()


def test_authenticated_key_and_admin_schemas_carry_semantic_cache_enabled() -> None:
    default_key = _make_key("00000000-0000-0000-0000-000000000903", "ser-ns")
    assert default_key.semantic_cache_enabled is None
    roundtrip = AuthenticatedKey.from_cache_json(default_key.to_cache_json())
    assert roundtrip.semantic_cache_enabled is None

    enabled_key = _make_key(
        "00000000-0000-0000-0000-000000000904",
        "ser-ns",
        semantic_cache_enabled=True,
    )
    roundtrip_enabled = AuthenticatedKey.from_cache_json(enabled_key.to_cache_json())
    assert roundtrip_enabled.semantic_cache_enabled is True

    create_req = CreateKeyRequest(name="k1", semantic_cache_enabled=True)
    assert create_req.semantic_cache_enabled is True
    patch_req = UpdateKeyRequest(semantic_cache_enabled=False)
    assert patch_req.semantic_cache_enabled is False
    resp_model = APIKeyResponse(
        id=uuid.UUID("00000000-0000-0000-0000-000000000904"),
        name="k1",
        key_prefix="gw_live_guard",
        rpm_limit=60,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="default",
        semantic_cache_enabled=True,
        is_active=True,
        created_at=datetime.now(UTC),
        last_used_at=None,
    )
    assert resp_model.semantic_cache_enabled is True


async def test_null_key_with_global_default_false_never_touches_semantic_cache() -> None:
    class _SpyNoCallEmbedder(DeterministicFakeEmbedder):
        def __init__(self) -> None:
            super().__init__(vector_map={}, loaded=True)
            self.embed_calls = 0

        async def embed_async(self, text: str) -> bytes:
            self.embed_calls += 1
            raise AssertionError(f"embed_async must not be called for NULL key: {text}")

    fake_redis = _InMemoryVectorSearchRedis()
    embedder = _SpyNoCallEmbedder()
    sem_cache = SemanticCache(embedder=embedder, threshold=0.92, enabled=True)
    await sem_cache.ensure_index(fake_redis)  # type: ignore[arg-type]

    upstream_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        prompt = json.loads(req.content)["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "id": f"null-def-{upstream_calls}",
                "object": "chat.completion",
                "created": 3000 + upstream_calls,
                "model": "mock-small",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"ok:{prompt}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = Settings(
        _env_file=None,
        admin_token="null-key-default-false-token",
        semantic_cache_enabled=True,
        semantic_cache_default_enabled=False,
    )
    assert settings.semantic_cache_default_enabled is False
    app = create_app(
        settings=settings,
        http_client=http_client,
        redis_client=fake_redis,  # type: ignore[arg-type]
        log_writer=RequestLogWriter(None),
        semantic_cache=sem_cache,
    )
    app.dependency_overrides[require_api_key] = lambda: _make_key(
        "00000000-0000-0000-0000-000000000905",
        "null-default-ns",
        semantic_cache_enabled=None,
    )

    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "What is connection pooling?"}],
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-GW-Cache"] == "MISS"

            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "What is connection pooling?"}],
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200
            assert r2.headers["X-GW-Cache"] == "HIT-EXACT"

            r3 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [{"role": "user", "content": "Explain connection pooling"}],
                    "temperature": 0.0,
                },
            )
            assert r3.status_code == 200
            assert r3.headers["X-GW-Cache"] == "MISS"
    finally:
        await http_client.aclose()

    assert embedder.embed_calls == 0
    assert fake_redis.search_calls == 0
    assert fake_redis.hashes == {}
    assert upstream_calls == 2

