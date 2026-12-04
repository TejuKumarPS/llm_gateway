"""create request_logs table

Revision ID: 0002_create_request_logs
Revises: 0001_create_api_keys
Create Date: 2026-12-04 15:45:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_create_request_logs"
down_revision: str | Sequence[str] | None = "0001_create_api_keys"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the `request_logs` table and required time-series indexes."""
    op.create_table(
        "request_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "ts",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("api_key_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("requested_model", sa.String(length=128), nullable=False),
        sa.Column("resolved_provider", sa.String(length=64), nullable=True),
        sa.Column("resolved_model", sa.String(length=128), nullable=True),
        sa.Column("route_reason", sa.String(length=128), nullable=True),
        sa.Column("cache_status", sa.String(length=32), nullable=False),
        sa.Column("similarity_score", sa.Float(), nullable=True),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("stream", sa.Boolean(), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False),
        sa.Column("completion_tokens", sa.Integer(), nullable=False),
        sa.Column("tokens_estimated", sa.Boolean(), nullable=False),
        sa.Column("cost_usd", sa.Numeric(precision=16, scale=10), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("ttfb_ms", sa.Float(), nullable=True),
        sa.Column("retries", sa.Integer(), nullable=False),
        sa.Column("fallback_used", sa.Boolean(), nullable=False),
        sa.Column("error_type", sa.String(length=64), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_request_logs_ts", "request_logs", ["ts"], unique=False)
    op.create_index(
        "ix_request_logs_api_key_id_ts",
        "request_logs",
        ["api_key_id", "ts"],
        unique=False,
    )


def downgrade() -> None:
    """Drop the `request_logs` table and its indexes."""
    op.drop_index("ix_request_logs_api_key_id_ts", table_name="request_logs")
    op.drop_index("ix_request_logs_ts", table_name="request_logs")
    op.drop_table("request_logs")
