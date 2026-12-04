"""Admin API endpoints for API key lifecycle management."""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import (
    generate_api_key,
    invalidate_auth_cache,
    require_admin_token,
)
from app.core.errors import GatewayError
from app.db.models import APIKey
from app.db.session import get_db_session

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


class UpdateKeyRequest(BaseModel):
    """Payload to update limits, namespace, or activation status of an API key."""

    name: str | None = Field(default=None, min_length=1, max_length=128)
    rpm_limit: int | None = Field(default=None, ge=0)
    tpm_limit: int | None = Field(default=None, ge=0)
    daily_budget_usd: float | None = Field(default=None, gt=0)
    cache_namespace: str | None = Field(default=None, min_length=1, max_length=128)
    is_active: bool | None = None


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
