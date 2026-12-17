"""index builds chunks embeddings

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A no-op if it exists; creating it needs a superuser (see scripts/setup_postgres.sh).
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "index_builds",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("collection_id", sa.Uuid(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "queued",
                "running",
                "succeeded",
                "failed",
                name="status",
                native_enum=False,
                create_constraint=True,
                length=20,
            ),
            nullable=False,
        ),
        sa.Column("chunking_strategy", sa.String(length=50), nullable=False),
        sa.Column("chunking_config", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("embedding_model", sa.String(length=100), nullable=False),
        sa.Column("embedding_revision", sa.String(length=100), nullable=True),
        sa.Column("embedding_dimensions", sa.Integer(), nullable=False),
        sa.Column("distance_metric", sa.String(length=20), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("error_details", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_index_builds_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_index_builds")),
    )
    op.create_index(
        op.f("ix_index_builds_collection_id"), "index_builds", ["collection_id"], unique=False
    )
    op.create_index(
        "uq_index_builds_active_collection",
        "index_builds",
        ["collection_id"],
        unique=True,
        postgresql_where=sa.text("is_active"),
    )
    op.create_table(
        "chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("index_build_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("collection_id", sa.Uuid(), nullable=False),
        sa.Column("parent_chunk_id", sa.Uuid(), nullable=True),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column(
            "metadata", postgresql.JSONB(astext_type=sa.Text()), server_default="{}", nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_chunks_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_chunks_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["index_build_id"],
            ["index_builds.id"],
            name=op.f("fk_chunks_index_build_id_index_builds"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["parent_chunk_id"],
            ["chunks.id"],
            name=op.f("fk_chunks_parent_chunk_id_chunks"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunks")),
    )
    op.create_index(op.f("ix_chunks_document_id"), "chunks", ["document_id"], unique=False)
    op.create_index(op.f("ix_chunks_parent_chunk_id"), "chunks", ["parent_chunk_id"], unique=False)
    op.create_index(
        "uq_chunks_build_document_position",
        "chunks",
        ["index_build_id", "document_id", "chunk_index"],
        unique=True,
    )
    op.create_table(
        "index_build_documents",
        sa.Column("index_build_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("checksum", sa.String(length=64), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "queued",
                "running",
                "succeeded",
                "failed",
                name="status",
                native_enum=False,
                create_constraint=True,
                length=20,
            ),
            nullable=False,
        ),
        sa.Column("chunk_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column(
            "warnings", postgresql.JSONB(astext_type=sa.Text()), server_default="[]", nullable=False
        ),
        sa.Column("error_details", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_index_build_documents_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["index_build_id"],
            ["index_builds.id"],
            name=op.f("fk_index_build_documents_index_build_id_index_builds"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "index_build_id", "document_id", name=op.f("pk_index_build_documents")
        ),
    )
    op.create_index(
        op.f("ix_index_build_documents_document_id"),
        "index_build_documents",
        ["document_id"],
        unique=False,
    )
    op.create_table(
        "parsed_documents",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("parser_name", sa.String(length=100), nullable=False),
        sa.Column("parser_version", sa.String(length=50), nullable=False),
        sa.Column("content", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_parsed_documents_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("document_id", name=op.f("pk_parsed_documents")),
    )
    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("index_build_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunks.id"],
            name=op.f("fk_chunk_embeddings_chunk_id_chunks"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_chunk_embeddings_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["index_build_id"],
            ["index_builds.id"],
            name=op.f("fk_chunk_embeddings_index_build_id_index_builds"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("chunk_id", name=op.f("pk_chunk_embeddings")),
    )
    op.create_index(
        op.f("ix_chunk_embeddings_document_id"), "chunk_embeddings", ["document_id"], unique=False
    )
    op.create_index(
        "ix_chunk_embeddings_hnsw",
        "chunk_embeddings",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(
        op.f("ix_chunk_embeddings_index_build_id"),
        "chunk_embeddings",
        ["index_build_id"],
        unique=False,
    )
    op.add_column("background_jobs", sa.Column("index_build_id", sa.Uuid(), nullable=True))
    op.alter_column("background_jobs", "document_id", existing_type=sa.UUID(), nullable=True)
    op.create_index(
        op.f("ix_background_jobs_index_build_id"),
        "background_jobs",
        ["index_build_id"],
        unique=False,
    )
    op.create_foreign_key(
        op.f("fk_background_jobs_index_build_id_index_builds"),
        "background_jobs",
        "index_builds",
        ["index_build_id"],
        ["id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    op.execute("DELETE FROM background_jobs WHERE document_id IS NULL")
    op.drop_constraint(
        op.f("fk_background_jobs_index_build_id_index_builds"),
        "background_jobs",
        type_="foreignkey",
    )
    op.drop_index(op.f("ix_background_jobs_index_build_id"), table_name="background_jobs")
    op.alter_column("background_jobs", "document_id", existing_type=sa.UUID(), nullable=False)
    op.drop_column("background_jobs", "index_build_id")
    op.drop_index(op.f("ix_chunk_embeddings_index_build_id"), table_name="chunk_embeddings")
    op.drop_index(
        "ix_chunk_embeddings_hnsw",
        table_name="chunk_embeddings",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.drop_index(op.f("ix_chunk_embeddings_document_id"), table_name="chunk_embeddings")
    op.drop_table("chunk_embeddings")
    op.drop_table("parsed_documents")
    op.drop_index(op.f("ix_index_build_documents_document_id"), table_name="index_build_documents")
    op.drop_table("index_build_documents")
    op.drop_index("uq_chunks_build_document_position", table_name="chunks")
    op.drop_index(op.f("ix_chunks_parent_chunk_id"), table_name="chunks")
    op.drop_index(op.f("ix_chunks_document_id"), table_name="chunks")
    op.drop_table("chunks")
    op.drop_index(
        "uq_index_builds_active_collection",
        table_name="index_builds",
        postgresql_where=sa.text("is_active"),
    )
    op.drop_index(op.f("ix_index_builds_collection_id"), table_name="index_builds")
    op.drop_table("index_builds")
