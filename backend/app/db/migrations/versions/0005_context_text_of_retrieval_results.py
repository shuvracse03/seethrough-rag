"""context text of retrieval results

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("retrieval_results", sa.Column("context_text", sa.Text(), nullable=True))
    op.add_column(
        "retrieval_results",
        sa.Column("context_chunk_ids", postgresql.JSONB(), server_default="[]", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("retrieval_results", "context_chunk_ids")
    op.drop_column("retrieval_results", "context_text")
