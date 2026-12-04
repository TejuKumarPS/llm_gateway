"""Integration tests against real Redis Stack for atomic RPM token bucket rate limiting."""

import asyncio
import math
import os
import time
import uuid

import httpx
import pytest
from redis.asyncio import Redis

from app.core.auth import AuthenticatedKey, require_api_key
from app.core.config import Settings
from app.main import create_app
from app.pipeline.ratelimit import RPM_BUCKET_TTL_SECONDS, RPMRateLimiter, rpm_bucket_key
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app


async def _redis_available(redis_url: str) -> bool:
    redis = Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=1.0)
    try:
        await redis.ping()
        return True
    except Exception:
        return False
    finally:
        await redis.aclose()


async def test_real_redis_atomicity_250_concurrent_requests() -> None:
    """Fire 250 concurrent requests at rpm_limit=10 and verify at most 10 succeed."""
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    if not await _redis_available(redis_url):
        pytest.skip("Redis is not reachable on localhost")

    key_id = uuid.uuid4()
    bucket_key = rpm_bucket_key(key_id)
    rpm_limit = 10
    total_requests = 250

    redis = Redis.from_url(redis_url, decode_responses=True)
    mock_app = create_mock_app(MockSettings(output_tokens=2))
    upstream_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app))

    auth_key = AuthenticatedKey(
        id=key_id,
        name="atomicity-test",
        key_prefix="gw_live_atomic",
        rpm_limit=rpm_limit,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="atomicity-test",
        is_active=True,
    )
    app = create_app(
        settings=Settings(_env_file=None, admin_token="integration-admin-secret"),
        http_client=upstream_client,
        redis_client=redis,
    )
    app.dependency_overrides[require_api_key] = lambda: auth_key

    try:
        await redis.delete(bucket_key)
        start = time.perf_counter()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as client:

            async def send_one() -> httpx.Response:
                return await client.post(
                    "/v1/chat/completions",
                    json={"model": "fast", "messages": [{"role": "user", "content": "ping"}]},
                )

            responses = await asyncio.gather(*(send_one() for _ in range(total_requests)))
        elapsed_seconds = time.perf_counter() - start

        allowed = [r for r in responses if r.status_code == 200]
        limited = [r for r in responses if r.status_code == 429]
        max_allowed = rpm_limit + math.ceil(elapsed_seconds * rpm_limit / 60.0) + 0

        assert len(allowed) + len(limited) == total_requests
        assert 1 <= len(allowed) <= max_allowed, (
            f"allowed={len(allowed)} exceeded max_allowed={max_allowed} "
            f"(limit={rpm_limit}, elapsed_seconds={elapsed_seconds:.4f}s)"
        )
        assert len(limited) >= total_requests - max_allowed, (
            f"limited={len(limited)} below expected={total_requests - max_allowed} "
            f"(allowed={len(allowed)}, elapsed_seconds={elapsed_seconds:.4f}s)"
        )

        for resp in allowed:
            assert resp.headers["X-RateLimit-Limit"] == str(rpm_limit)
            assert int(resp.headers["X-RateLimit-Remaining"]) >= 0
            assert int(resp.headers["X-RateLimit-Reset"]) > 0

        for resp in limited:
            assert resp.json()["error"]["code"] == "rate_limit_exceeded"
            assert resp.headers["X-RateLimit-Limit"] == str(rpm_limit)
            assert resp.headers["X-RateLimit-Remaining"] == "0"
            assert int(resp.headers["Retry-After"]) >= 1
            assert int(resp.headers["X-RateLimit-Reset"]) > 0

        ttl = await redis.ttl(bucket_key)
        assert 0 < ttl <= RPM_BUCKET_TTL_SECONDS
    finally:
        await redis.delete(bucket_key)
        await upstream_client.aclose()
        await redis.aclose()


async def test_real_redis_bucket_ttl_and_refill() -> None:
    """Verify bucket expires idle keys and refills tokens over real Redis TIME."""
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    if not await _redis_available(redis_url):
        pytest.skip("Redis is not reachable on localhost")

    key_id = uuid.uuid4()
    bucket_key = rpm_bucket_key(key_id)
    # 120 RPM = 2 tokens/second -> 1 token refills in 0.5 s.
    auth_key = AuthenticatedKey(
        id=key_id,
        name="refill-test",
        key_prefix="gw_live_refill",
        rpm_limit=120,
        tpm_limit=100_000,
        daily_budget_usd=None,
        cache_namespace="refill-test",
        is_active=True,
    )
    redis = Redis.from_url(redis_url, decode_responses=True)
    limiter = RPMRateLimiter()

    try:
        await redis.delete(bucket_key)
        # Drain full bucket of 120 tokens in one call (cost=120)
        first = await limiter.check_rpm(redis, auth_key, cost=120)
        assert first.allowed is True
        assert first.remaining == 0

        denied = await limiter.check_rpm(redis, auth_key, cost=1)
        assert denied.allowed is False
        assert denied.retry_after_seconds >= 1

        ttl = await redis.ttl(bucket_key)
        assert 0 < ttl <= RPM_BUCKET_TTL_SECONDS

        # Wait slightly over 0.5s so at least 1 token refills via Redis TIME
        await asyncio.sleep(0.6)
        refilled = await limiter.check_rpm(redis, auth_key, cost=1)
        assert refilled.allowed is True
    finally:
        await redis.delete(bucket_key)
        await redis.aclose()
