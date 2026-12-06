"""Health and readiness check endpoints."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe - returns 200 if the process is running."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    """Readiness probe - requires embedder loaded (when enabled), Redis, and Postgres."""
    checks: dict[str, str] = {}
    ready = True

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
    else:
        try:
            async with session_factory() as session:
                await session.execute(text("SELECT 1"))
            checks["postgres"] = "ok"
        except Exception:
            checks["postgres"] = "unavailable"
            ready = False

    status_code = 200 if ready else 503
    return JSONResponse(
        status_code=status_code,
        content={"status": "ok" if ready else "not_ready", "checks": checks},
    )
