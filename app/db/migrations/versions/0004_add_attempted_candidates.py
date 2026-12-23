"""add nullable attempted_candidates column to request_logs

Revision ID: 0004_attempted_candidates
Revises: 0003_api_key_semantic_cache
Create Date: 2026-12-23 12:30:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_attempted_candidates"
down_revision: str | Sequence[str] | None = "0003_api_key_semantic_cache"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add nullable `attempted_candidates` count column to `request_logs`."""
    op.add_column(
        "request_logs",
        sa.Column("attempted_candidates", sa.Integer(), nullable=True),
    )


def downgrade() -> None:
    """Drop `attempted_candidates` column from `request_logs`."""
    op.drop_column("request_logs", "attempted_candidates")
