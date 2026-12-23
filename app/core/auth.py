"""API key generation, hashing, bearer authentication, and Redis auth caching."""

import asyncio
import hashlib
import hmac
import json
import math
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import Request
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.errors import (
    AuthenticationError,
    GatewayError,
    PermissionDeniedError,
    ServiceUnavailableError,
)
from app.core.redis_backoff import DatabaseBackoff, RedisBackoff
from app.db.models import APIKey
from app.db.session import is_db_transient_error, raise_db_unavailable

logger = structlog.get_logger(__name__)

KEY_PREFIX_LITERAL = "gw_live_"
AUTH_CACHE_TTL_SECONDS = 60


def hash_api_key(raw_key: str) -> str:
    """Return the hex-encoded SHA-256 hash of a raw API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Generate a high-entropy `gw_live_` key and return `(raw_key, key_hash, key_prefix)`."""
    raw_key = f"{KEY_PREFIX_LITERAL}{secrets.token_urlsafe(32)}"
    return raw_key, hash_api_key(raw_key), raw_key[:16]


@dataclass(slots=True)
class AuthenticatedKey:
    """Resolved API key metadata attached to authenticated client requests."""

    id: uuid.UUID
    name: str
    key_prefix: str
    rpm_limit: int
    tpm_limit: int
    daily_budget_usd: float | None
    cache_namespace: str
    is_active: bool
    semantic_cache_enabled: bool | None = None

    @classmethod
    def from_orm(cls, row: APIKey) -> "AuthenticatedKey":
        """Build an `AuthenticatedKey` from an `APIKey` ORM instance."""
        return cls(
            id=row.id,
            name=row.name,
            key_prefix=row.key_prefix,
            rpm_limit=row.rpm_limit,
            tpm_limit=row.tpm_limit,
            daily_budget_usd=(
                float(row.daily_budget_usd) if row.daily_budget_usd is not None else None
            ),
            cache_namespace=row.cache_namespace or str(row.id),
            is_active=row.is_active,
            semantic_cache_enabled=row.semantic_cache_enabled,
        )

    def to_cache_json(self) -> str:
        """Serialize for Redis caching (`gw:auth:{key_hash}`)."""
        return json.dumps(
            {
                "id": str(self.id),
                "name": self.name,
                "key_prefix": self.key_prefix,
                "rpm_limit": self.rpm_limit,
                "tpm_limit": self.tpm_limit,
                "daily_budget_usd": self.daily_budget_usd,
                "cache_namespace": self.cache_namespace,
                "is_active": self.is_active,
                "semantic_cache_enabled": self.semantic_cache_enabled,
            }
        )

    @classmethod
    def from_cache_json(cls, raw: str | bytes) -> "AuthenticatedKey":
        """Deserialize from cached JSON in Redis."""
        data: dict[str, Any] = json.loads(raw)
        raw_sem = data.get("semantic_cache_enabled")
        return cls(
            id=uuid.UUID(data["id"]),
            name=str(data["name"]),
            key_prefix=str(data["key_prefix"]),
            rpm_limit=int(data["rpm_limit"]),
            tpm_limit=int(data["tpm_limit"]),
            daily_budget_usd=(
                float(data["daily_budget_usd"])
                if data.get("daily_budget_usd") is not None
                else None
            ),
            cache_namespace=str(data["cache_namespace"]),
            is_active=bool(data["is_active"]),
            semantic_cache_enabled=bool(raw_sem) if raw_sem is not None else None,
        )


def _extract_bearer_token(request: Request) -> str:
    """Extract the bearer token from `Authorization: Bearer <token>`."""
    header = request.headers.get("authorization")
    if not header:
        raise AuthenticationError("Missing Authorization header", code="missing_api_key")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise AuthenticationError("Invalid Authorization header format", code="invalid_api_key")
    return token.strip()


def auth_cache_key(key_hash: str) -> str:
    """Return the Redis key used to cache an API key lookup."""
    return f"gw:auth:{key_hash}"


async def invalidate_auth_cache(redis_client: Redis | None, key_hash: str) -> None:
    """Delete a cached API key record from Redis (best-effort)."""
    if redis_client is None:
        return
    try:
        await redis_client.delete(auth_cache_key(key_hash))
    except (RedisError, OSError) as exc:
        logger.warning("auth_cache_invalidate_failed", error=str(exc))


async def require_admin_token(request: Request) -> None:
    """FastAPI dependency enforcing `Authorization: Bearer <ADMIN_TOKEN>`."""
    token = _extract_bearer_token(request)
    settings: Settings = request.app.state.settings
    expected = settings.admin_token
    if not expected or not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        raise AuthenticationError("Invalid admin token", code="invalid_admin_token")


async def require_api_key(request: Request) -> AuthenticatedKey:
    """FastAPI dependency authenticating client routes via SHA-256 + Redis cache."""
    raw_key = _extract_bearer_token(request)
    key_hash = hash_api_key(raw_key)
    redis_client: Redis | None = getattr(request.app.state, "redis_client", None)
    redis_backoff: RedisBackoff | None = getattr(request.app.state, "redis_backoff", None)
    cache_key = auth_cache_key(key_hash)

    auth_key: AuthenticatedKey | None = None
    if redis_client is not None and not (redis_backoff is not None and redis_backoff.should_skip()):
        try:
            cached = await redis_client.get(cache_key)
            if redis_backoff is not None:
                redis_backoff.record_success()
            if cached is not None:
                auth_key = AuthenticatedKey.from_cache_json(cached)
        except (RedisError, OSError) as exc:
            if redis_backoff is not None:
                redis_backoff.record_failure()
            logger.warning("auth_cache_read_failed", error=str(exc))
        except (ValueError, KeyError) as exc:
            logger.warning("auth_cache_read_failed", error=str(exc))

    if auth_key is None:
        settings: Settings | None = getattr(request.app.state, "settings", None)
        metrics = getattr(request.app.state, "metrics", None)
        db_backoff: DatabaseBackoff | None = getattr(request.app.state, "db_backoff", None)
        connect_timeout = float(getattr(settings, "db_connect_timeout_seconds", 5.0))
        backoff_retry_after = max(
            1,
            math.ceil(
                db_backoff.backoff_seconds
                if db_backoff is not None and db_backoff.backoff_seconds > 0
                else connect_timeout
            ),
        )

        if db_backoff is not None and db_backoff.should_skip():
            skip_retry_after = max(
                1, math.ceil(db_backoff.remaining_seconds() or backoff_retry_after)
            )
            if metrics is not None:
                metrics.record_db_backoff_skipped(component="auth")
            logger.warning(
                "postgres_auth_skipped_backoff",
                component="auth",
                retry_after_seconds=skip_retry_after,
            )
            raise ServiceUnavailableError(
                "Database temporarily unavailable",
                code="service_unavailable",
                headers={"Retry-After": str(skip_retry_after)},
            )

        session_factory: async_sessionmaker[AsyncSession] | None = getattr(
            request.app.state, "session_factory", None
        )
        if session_factory is None:
            if db_backoff is not None:
                db_backoff.record_failure()
            raise_db_unavailable(
                None,
                component="auth",
                metrics=metrics,
                retry_after_seconds=backoff_retry_after,
            )

        async def _lookup_in_db() -> AuthenticatedKey:
            async with session_factory() as session:
                result = await session.execute(select(APIKey).where(APIKey.key_hash == key_hash))
                row = result.scalar_one_or_none()
                if row is None:
                    raise AuthenticationError("Invalid API key", code="invalid_api_key")

                resolved = AuthenticatedKey.from_orm(row)
                if row.is_active:
                    row.last_used_at = datetime.now(UTC)
                    await session.commit()
                return resolved

        try:
            auth_key = await asyncio.wait_for(_lookup_in_db(), timeout=max(0.001, connect_timeout))
            if db_backoff is not None:
                db_backoff.record_success()
        except AuthenticationError:
            if db_backoff is not None:
                db_backoff.record_success()
            raise
        except GatewayError:
            raise
        except Exception as exc:
            if is_db_transient_error(exc):
                if db_backoff is not None:
                    db_backoff.record_failure()
                raise_db_unavailable(
                    exc,
                    component="auth",
                    metrics=metrics,
                    retry_after_seconds=backoff_retry_after,
                )
            raise

        if redis_client is not None and not (
            redis_backoff is not None and redis_backoff.should_skip()
        ):
            try:
                await redis_client.set(
                    cache_key,
                    auth_key.to_cache_json(),
                    ex=AUTH_CACHE_TTL_SECONDS,
                )
                if redis_backoff is not None:
                    redis_backoff.record_success()
            except (RedisError, OSError) as exc:
                if redis_backoff is not None:
                    redis_backoff.record_failure()
                logger.warning("auth_cache_write_failed", error=str(exc))

    if not auth_key.is_active:
        raise PermissionDeniedError("API key is disabled", code="key_disabled")

    request.state.api_key = auth_key
    structlog.contextvars.bind_contextvars(api_key_id=str(auth_key.id))
    return auth_key
