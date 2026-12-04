"""Prometheus metrics scraping endpoint (`GET /metrics`)."""

from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.core.auth import require_admin_token
from app.core.config import Settings
from app.metrics import GatewayMetrics

router = APIRouter(tags=["metrics"])


async def _require_metrics_access(request: Request) -> None:
    """Require `ADMIN_TOKEN` bearer auth unless `METRICS_PUBLIC=true`."""
    settings: Settings = request.app.state.settings
    if settings.metrics_public:
        return
    await require_admin_token(request)


@router.get("/metrics", dependencies=[Depends(_require_metrics_access)])
async def metrics_endpoint(request: Request) -> Response:
    """Expose Prometheus metrics in text exposition format."""
    metrics: GatewayMetrics = request.app.state.metrics
    payload = generate_latest(metrics.registry)
    return Response(content=payload, media_type=CONTENT_TYPE_LATEST)
