"""retrieval metrics at every k

Revision ID: 0007
Revises: 0006
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the column; results saved earlier simply have none."""
    op.add_column(
        "evaluation_results",
        sa.Column("metrics_by_k", postgresql.JSONB(), server_default="{}", nullable=False),
    )


def downgrade() -> None:
    """Drop the column."""
    op.drop_column("evaluation_results", "metrics_by_k")
