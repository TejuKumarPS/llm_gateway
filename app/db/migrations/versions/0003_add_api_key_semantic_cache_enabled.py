"""add nullable semantic_cache_enabled column to api_keys

Revision ID: 0003_api_key_semantic_cache
Revises: 0002_create_request_logs
Create Date: 2026-12-06 14:35:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_api_key_semantic_cache"
down_revision: str | Sequence[str] | None = "0002_create_request_logs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable per-key `semantic_cache_enabled` column (NULL uses global default)."""
    op.add_column(
        "api_keys",
        sa.Column("semantic_cache_enabled", sa.Boolean(), nullable=True),
    )


def downgrade() -> None:
    """Drop `semantic_cache_enabled` column from `api_keys`."""
    op.drop_column("api_keys", "semantic_cache_enabled")
