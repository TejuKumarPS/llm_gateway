"""Admin API endpoints for API key lifecycle management."""

import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import (
    generate_api_key,
    invalidate_auth_cache,
    require_admin_token,
)
from app.core.config import ModelsConfig
from app.core.errors import BadRequestError, GatewayError
from app.db.models import APIKey, RequestLog
from app.db.session import get_db_session
from app.pipeline.circuit_breaker import CircuitBreaker, configured_candidates

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin_token)],
)


class CreateKeyRequest(BaseModel):
    """Payload to issue a new client API key."""

    name: str = Field(min_length=1, max_length=128)
    rpm_limit: int = Field(default=60, ge=0)
    tpm_limit: int = Field(default=100_000, ge=0)
    daily_budget_usd: float | None = Field(default=None, gt=0)
    cache_namespace: str | None = Field(default=None, min_length=1, max_length=128)
    semantic_cache_enabled: bool | None = None


class UpdateKeyRequest(BaseModel):
    """Payload to update limits, namespace, or activation status of an API key."""

    name: str | None = Field(default=None, min_length=1, max_length=128)
    rpm_limit: int | None = Field(default=None, ge=0)
    tpm_limit: int | None = Field(default=None, ge=0)
    daily_budget_usd: float | None = Field(default=None, gt=0)
    cache_namespace: str | None = Field(default=None, min_length=1, max_length=128)
    is_active: bool | None = None
    semantic_cache_enabled: bool | None = None


class APIKeyResponse(BaseModel):
    """Public metadata for an API key (prefix only, never key_hash or secret)."""

    id: uuid.UUID
    name: str
    key_prefix: str
    rpm_limit: int
    tpm_limit: int
    daily_budget_usd: float | None
    cache_namespace: str | None
    is_active: bool
    semantic_cache_enabled: bool | None
    created_at: datetime
    last_used_at: datetime | None

    @classmethod
    def from_orm_row(cls, row: APIKey) -> "APIKeyResponse":
        """Serialize an `APIKey` row without exposing its hash."""
        return cls(
            id=row.id,
            name=row.name,
            key_prefix=row.key_prefix,
            rpm_limit=row.rpm_limit,
            tpm_limit=row.tpm_limit,
            daily_budget_usd=(
                float(row.daily_budget_usd) if row.daily_budget_usd is not None else None
            ),
            cache_namespace=row.cache_namespace,
            is_active=row.is_active,
            semantic_cache_enabled=row.semantic_cache_enabled,
            created_at=row.created_at,
            last_used_at=row.last_used_at,
        )


class CreateKeyResponse(APIKeyResponse):
    """Response returned once upon key creation, including the full plaintext key."""

    key: str


async def _get_key_or_404(session: AsyncSession, key_id: uuid.UUID) -> APIKey:
    result = await session.execute(select(APIKey).where(APIKey.id == key_id))
    row = result.scalar_one_or_none()
    if row is None:
        raise GatewayError(
            f"API key '{key_id}' not found",
            status_code=404,
            error_type="invalid_request_error",
            code="key_not_found",
            param="id",
        )
    return row


@router.post("/keys", response_model=CreateKeyResponse, status_code=201)
async def create_key(
    payload: CreateKeyRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> CreateKeyResponse:
    """Create a new API key and return the full secret once."""
    raw_key, key_hash, key_prefix = generate_api_key()
    row = APIKey(
        name=payload.name,
        key_hash=key_hash,
        key_prefix=key_prefix,
        rpm_limit=payload.rpm_limit,
        tpm_limit=payload.tpm_limit,
        daily_budget_usd=payload.daily_budget_usd,
        cache_namespace=payload.cache_namespace,
        semantic_cache_enabled=payload.semantic_cache_enabled,
        is_active=True,
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)

    base = APIKeyResponse.from_orm_row(row)
    return CreateKeyResponse(**base.model_dump(), key=raw_key)


@router.get("/keys", response_model=list[APIKeyResponse])
async def list_keys(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> list[APIKeyResponse]:
    """List all API keys (prefix only)."""
    result = await session.execute(select(APIKey).order_by(APIKey.created_at.desc()))
    return [APIKeyResponse.from_orm_row(row) for row in result.scalars().all()]


@router.patch("/keys/{key_id}", response_model=APIKeyResponse)
async def update_key(
    key_id: uuid.UUID,
    payload: UpdateKeyRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> APIKeyResponse:
    """Update rate limits, daily budget, namespace, or active state for an API key."""
    row = await _get_key_or_404(session, key_id)

    for field in payload.model_fields_set:
        setattr(row, field, getattr(payload, field))

    await session.commit()
    await session.refresh(row)

    redis_client: Redis | None = getattr(request.app.state, "redis_client", None)
    await invalidate_auth_cache(redis_client, row.key_hash)
    return APIKeyResponse.from_orm_row(row)


@router.delete("/keys/{key_id}", response_model=APIKeyResponse)
async def revoke_key(
    key_id: uuid.UUID,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> APIKeyResponse:
    """Revoke an API key by deactivating it and invalidating its auth cache."""
    row = await _get_key_or_404(session, key_id)
    row.is_active = False
    await session.commit()
    await session.refresh(row)

    redis_client: Redis | None = getattr(request.app.state, "redis_client", None)
    await invalidate_auth_cache(redis_client, row.key_hash)
    return APIKeyResponse.from_orm_row(row)


class UsageAggregate(BaseModel):
    """Aggregated request, token, virtual cost, and cache metrics."""

    requests: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    cache_hits: int
    cache_hit_ratio: float


class KeyUsageResponse(UsageAggregate):
    """Usage breakdown for a single `api_key_id`."""

    api_key_id: uuid.UUID | None


class ModelUsageResponse(UsageAggregate):
    """Usage breakdown for a single `(provider, model)` pair."""

    provider: str | None
    model: str


class UsageReportResponse(BaseModel):
    """Response payload for `GET /admin/usage`."""

    totals: UsageAggregate
    by_key: list[KeyUsageResponse]
    by_model: list[ModelUsageResponse]


def _parse_optional_uuid(raw: str | None) -> uuid.UUID | None:
    if raw is None or not raw.strip():
        return None
    try:
        return uuid.UUID(raw.strip())
    except ValueError as exc:
        raise BadRequestError(
            f"Invalid UUID for key_id: '{raw}'",
            code="invalid_key_id",
            param="key_id",
        ) from exc


def _parse_optional_dt(raw: str | None, param: str) -> datetime | None:
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise BadRequestError(
            f"Invalid ISO-8601 timestamp for '{param}': '{raw}'",
            code="invalid_timestamp",
            param=param,
        ) from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def _build_aggregate(
    requests: int,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    cache_hits: int,
) -> UsageAggregate:
    ratio = round(cache_hits / requests, 6) if requests > 0 else 0.0
    return UsageAggregate(
        requests=requests,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost_usd=round(cost_usd, 10),
        cache_hits=cache_hits,
        cache_hit_ratio=ratio,
    )


@router.get("/usage", response_model=UsageReportResponse)
async def get_usage(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    key_id: Annotated[str | None, Query()] = None,
    from_ts: Annotated[str | None, Query(alias="from")] = None,
    to_ts: Annotated[str | None, Query(alias="to")] = None,
) -> UsageReportResponse:
    """Return aggregated usage, virtual cost, and cache hit ratio per key and per model."""
    parsed_key_id = _parse_optional_uuid(key_id)
    parsed_from = _parse_optional_dt(from_ts, "from")
    parsed_to = _parse_optional_dt(to_ts, "to")

    conditions = []
    if parsed_key_id is not None:
        conditions.append(RequestLog.api_key_id == parsed_key_id)
    if parsed_from is not None:
        conditions.append(RequestLog.ts >= parsed_from)
    if parsed_to is not None:
        conditions.append(RequestLog.ts < parsed_to)

    cache_hit_expr = func.coalesce(
        func.sum(
            case(
                (RequestLog.cache_status.in_(("HIT-EXACT", "HIT-SEMANTIC")), 1),
                else_=0,
            )
        ),
        0,
    )

    by_key_stmt = (
        select(
            RequestLog.api_key_id,
            func.count(RequestLog.id).label("requests"),
            func.coalesce(func.sum(RequestLog.prompt_tokens), 0).label("prompt_tokens"),
            func.coalesce(func.sum(RequestLog.completion_tokens), 0).label("completion_tokens"),
            func.coalesce(func.sum(RequestLog.cost_usd), 0).label("cost_usd"),
            cache_hit_expr.label("cache_hits"),
        )
        .where(*conditions)
        .group_by(RequestLog.api_key_id)
    )
    key_rows = (await session.execute(by_key_stmt)).all()

    by_key: list[KeyUsageResponse] = []
    tot_req = 0
    tot_prompt = 0
    tot_comp = 0
    tot_cost = 0.0
    tot_hits = 0
    for row in key_rows:
        reqs = int(row.requests)
        pt = int(row.prompt_tokens)
        ct = int(row.completion_tokens)
        cost = float(row.cost_usd)
        hits = int(row.cache_hits)
        agg = _build_aggregate(reqs, pt, ct, cost, hits)
        by_key.append(KeyUsageResponse(api_key_id=row.api_key_id, **agg.model_dump()))
        tot_req += reqs
        tot_prompt += pt
        tot_comp += ct
        tot_cost += cost
        tot_hits += hits

    model_label = func.coalesce(RequestLog.resolved_model, RequestLog.requested_model)
    by_model_stmt = (
        select(
            RequestLog.resolved_provider.label("provider"),
            model_label.label("model"),
            func.count(RequestLog.id).label("requests"),
            func.coalesce(func.sum(RequestLog.prompt_tokens), 0).label("prompt_tokens"),
            func.coalesce(func.sum(RequestLog.completion_tokens), 0).label("completion_tokens"),
            func.coalesce(func.sum(RequestLog.cost_usd), 0).label("cost_usd"),
            cache_hit_expr.label("cache_hits"),
        )
        .where(*conditions)
        .group_by(RequestLog.resolved_provider, model_label)
    )
    model_rows = (await session.execute(by_model_stmt)).all()

    by_model = [
        ModelUsageResponse(
            provider=row.provider,
            model=str(row.model),
            **_build_aggregate(
                int(row.requests),
                int(row.prompt_tokens),
                int(row.completion_tokens),
                float(row.cost_usd),
                int(row.cache_hits),
            ).model_dump(),
        )
        for row in model_rows
    ]

    totals = _build_aggregate(tot_req, tot_prompt, tot_comp, tot_cost, tot_hits)
    return UsageReportResponse(totals=totals, by_key=by_key, by_model=by_model)


class CircuitStatusResponse(BaseModel):
    """Circuit breaker status for a configured `(provider, model)` candidate."""

    provider: str
    model: str
    state: str
    open_until: str | None
    consecutive_failures: int
    error_rate: float


class CircuitsListResponse(BaseModel):
    """All configured candidate circuits and their current state."""

    enabled: bool
    circuits: list[CircuitStatusResponse]


@router.get("/circuits", response_model=CircuitsListResponse)
async def list_circuits(request: Request) -> CircuitsListResponse:
    """Return circuit breaker state for every configured candidate."""
    models_config: ModelsConfig = request.app.state.models_config
    breaker: CircuitBreaker | None = getattr(request.app.state, "circuit_breaker", None)
    if breaker is None:
        return CircuitsListResponse(
            enabled=False,
            circuits=[
                CircuitStatusResponse(
                    provider=c.provider,
                    model=c.model,
                    state="closed",
                    open_until=None,
                    consecutive_failures=0,
                    error_rate=0.0,
                )
                for c in configured_candidates(models_config)
            ],
        )

    statuses = await breaker.list_statuses(models_config)
    return CircuitsListResponse(
        enabled=breaker.enabled,
        circuits=[
            CircuitStatusResponse(
                provider=s.provider,
                model=s.model,
                state=s.state,
                open_until=s.open_until,
                consecutive_failures=s.consecutive_failures,
                error_rate=s.error_rate,
            )
            for s in statuses
        ],
    )


@router.post("/circuits/{provider}/{model:path}/reset", response_model=CircuitStatusResponse)
async def reset_circuit(provider: str, model: str, request: Request) -> CircuitStatusResponse:
    """Force a configured `(provider, model)` circuit closed."""
    models_config: ModelsConfig = request.app.state.models_config
    known = {(c.provider, c.model) for c in configured_candidates(models_config)}
    if (provider, model) not in known:
        raise GatewayError(
            "Configured circuit not found",
            status_code=404,
            error_type="invalid_request_error",
            code="not_found",
        )

    breaker: CircuitBreaker | None = getattr(request.app.state, "circuit_breaker", None)
    if breaker is not None:
        await breaker.reset_circuit(provider, model)
        target = next(
            c
            for c in configured_candidates(models_config)
            if (c.provider, c.model) == (provider, model)
        )
        status = await breaker.get_status(target)
        return CircuitStatusResponse(
            provider=status.provider,
            model=status.model,
            state=status.state,
            open_until=status.open_until,
            consecutive_failures=status.consecutive_failures,
            error_rate=status.error_rate,
        )

    return CircuitStatusResponse(
        provider=provider,
        model=model,
        state="closed",
        open_until=None,
        consecutive_failures=0,
        error_rate=0.0,
    )
