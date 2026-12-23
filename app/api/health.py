"""Health and readiness check endpoints."""

import asyncio
import math

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.db.session import classify_db_error_reason, is_db_transient_error

router = APIRouter(tags=["health"])
logger = structlog.get_logger(__name__)


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe - returns 200 if the process is running."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    """Readiness probe - requires embedder loaded (when enabled), Redis, and Postgres."""
    checks: dict[str, str] = {}
    ready = True
    postgres_failed = False

    settings = getattr(request.app.state, "settings", None)
    metrics = getattr(request.app.state, "metrics", None)
    connect_timeout = float(getattr(settings, "db_connect_timeout_seconds", 5.0))
    retry_after = max(1, math.ceil(connect_timeout))

    semantic_cache = getattr(request.app.state, "semantic_cache", None)
    if semantic_cache is not None and semantic_cache.enabled:
        if semantic_cache.embedder.is_loaded:
            checks["embedder"] = "ok"
        else:
            checks["embedder"] = "not_loaded"
            ready = False

    redis_client = getattr(request.app.state, "redis_client", None)
    if redis_client is None:
        checks["redis"] = "unavailable"
        ready = False
    else:
        try:
            await redis_client.ping()
            checks["redis"] = "ok"
        except Exception:
            checks["redis"] = "unavailable"
            ready = False

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        checks["postgres"] = "unavailable"
        ready = False
        postgres_failed = True
        if metrics is not None:
            metrics.record_db_error(component="readyz", reason="unavailable")
        logger.warning(
            "postgres_unavailable",
            component="readyz",
            reason="unavailable",
            error_type="MissingSessionFactory",
        )
    else:
        try:

            async def _ping_postgres() -> None:
                async with session_factory() as session:
                    await session.execute(text("SELECT 1"))

            await asyncio.wait_for(_ping_postgres(), timeout=max(0.001, connect_timeout))
            checks["postgres"] = "ok"
        except Exception as exc:
            if not is_db_transient_error(exc):
                raise
            checks["postgres"] = "unavailable"
            ready = False
            postgres_failed = True
            reason = classify_db_error_reason(exc)
            if metrics is not None:
                metrics.record_db_error(component="readyz", reason=reason)
            logger.warning(
                "postgres_unavailable",
                component="readyz",
                reason=reason,
                error_type=type(exc).__name__,
            )

    status_code = 200 if ready else 503
    headers = {"Retry-After": str(retry_after)} if postgres_failed else None
    return JSONResponse(
        status_code=status_code,
        content={"status": "ok" if ready else "not_ready", "checks": checks},
        headers=headers,
    )
