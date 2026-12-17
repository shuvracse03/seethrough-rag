"""bm25 search vector and per-stage retrieval scores

Revision ID: 0004
Revises: 0003
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A generated column also fills itself for chunks that already exist.
    op.add_column(
        "chunks",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('english'::regconfig, "
                "coalesce(metadata ->> 'context_prefix', '') || ' ' || content)",
                persisted=True,
            ),
        ),
    )
    op.add_column(
        "retrieval_results",
        sa.Column("scores", postgresql.JSONB(), server_default="{}", nullable=False),
    )
    # Settings saved by older runs were flat; give them the new shape.
    op.execute(
        """
        UPDATE query_runs SET config = config || jsonb_build_object(
            'retrieval', jsonb_build_object(
                'strategy', 'dense', 'parameters', config -> 'retrieval'),
            'reranking', jsonb_build_object('strategy', 'none', 'parameters', '{}'::jsonb))
        """
    )


def downgrade() -> None:
    op.drop_column("retrieval_results", "scores")
    op.drop_column("chunks", "search_vector")
