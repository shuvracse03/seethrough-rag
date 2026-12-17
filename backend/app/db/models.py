"""Database tables. Changing a model needs a new Alembic migration."""

import enum
import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DocumentStatus(enum.StrEnum):
    """Where a document is in its lifecycle."""

    UPLOADED = "uploaded"
    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXED = "indexed"
    FAILED = "failed"
    DELETED = "deleted"


class JobStatus(enum.StrEnum):
    """State of a background job or an index build."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def _enum(cls: type[enum.StrEnum], name: str) -> Enum:
    # VARCHAR + CHECK rather than a native enum, so later migrations stay simple.
    """Column type for an enum, stored as text with a CHECK constraint."""
    return Enum(
        cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=20,
        values_callable=lambda members: [m.value for m in members],
    )


class TimestampMixin:
    """Adds created_at and updated_at columns."""

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Collection(TimestampMixin, Base):
    """A named set of documents, for example `hr-policies`."""

    __tablename__ = "collections"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    # "metadata" is reserved on declarative classes, hence the attribute name.
    meta: Mapped[dict] = mapped_column("metadata", JSONB, default=dict, server_default="{}")


class Document(TimestampMixin, Base):
    """An uploaded file. The file itself lives in storage; this row describes it."""

    __tablename__ = "documents"
    __table_args__ = (
        # Duplicate detection: one live document per content hash in a collection.
        Index(
            "uq_documents_collection_checksum_live",
            "collection_id",
            "checksum",
            unique=True,
            postgresql_where=text("status <> 'deleted'"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(String(255))
    mime_type: Mapped[str] = mapped_column(String(127))
    file_size: Mapped[int] = mapped_column(BigInteger)
    checksum: Mapped[str] = mapped_column(String(64))  # SHA-256 hex
    storage_key: Mapped[str] = mapped_column(String(255))
    status: Mapped[DocumentStatus] = mapped_column(
        _enum(DocumentStatus, "status"), default=DocumentStatus.UPLOADED, index=True
    )
    version: Mapped[int] = mapped_column(default=1, server_default="1")
    # Filled in by ingestion (Milestone 2).
    parser_name: Mapped[str | None] = mapped_column(String(100))
    parser_version: Mapped[str | None] = mapped_column(String(50))
    chunking_config: Mapped[dict | None] = mapped_column(JSONB)
    error_details: Mapped[str | None] = mapped_column(Text)


class BackgroundJob(TimestampMixin, Base):
    """A unit of work for the Celery worker, with its outcome."""

    __tablename__ = "background_jobs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    job_type: Mapped[str] = mapped_column(String(50))
    # Exactly one of the three targets is set.
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    index_build_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("index_builds.id", ondelete="CASCADE"), index=True
    )
    evaluation_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("evaluations.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[JobStatus] = mapped_column(
        _enum(JobStatus, "status"), default=JobStatus.QUEUED, index=True
    )
    attempts: Mapped[int] = mapped_column(default=0, server_default="0")
    error_details: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# Matches the column type; another dimension needs a migration and a new index.
EMBEDDING_DIMENSIONS = 768


class IndexBuild(TimestampMixin, Base):
    """One chunking + embedding configuration applied to a snapshot of a collection."""

    __tablename__ = "index_builds"
    __table_args__ = (
        Index(
            "uq_index_builds_active_collection",
            "collection_id",
            unique=True,
            postgresql_where=text("is_active"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[JobStatus] = mapped_column(_enum(JobStatus, "status"), default=JobStatus.QUEUED)
    chunking_strategy: Mapped[str] = mapped_column(String(50))
    chunking_config: Mapped[dict] = mapped_column(JSONB)  # every parameter, defaults included
    embedding_model: Mapped[str] = mapped_column(String(100))
    embedding_revision: Mapped[str | None] = mapped_column(String(100))
    embedding_dimensions: Mapped[int]
    distance_metric: Mapped[str] = mapped_column(String(20), default="cosine")
    is_active: Mapped[bool] = mapped_column(default=False, server_default="false")
    error_details: Mapped[str | None] = mapped_column(Text)


class IndexBuildDocument(Base):
    """The corpus snapshot of a build, with the outcome for each document."""

    __tablename__ = "index_build_documents"

    index_build_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("index_builds.id", ondelete="CASCADE"), primary_key=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    checksum: Mapped[str] = mapped_column(String(64))
    status: Mapped[JobStatus] = mapped_column(_enum(JobStatus, "status"), default=JobStatus.QUEUED)
    chunk_count: Mapped[int] = mapped_column(default=0, server_default="0")
    warnings: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")
    error_details: Mapped[str | None] = mapped_column(Text)


class ParsedDocumentCache(Base):
    """Parser output, kept so that further index builds do not parse again."""

    __tablename__ = "parsed_documents"

    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    parser_name: Mapped[str] = mapped_column(String(100))
    parser_version: Mapped[str] = mapped_column(String(50))
    content: Mapped[dict] = mapped_column(JSONB)


class Chunk(Base):
    """A piece of a document, as cut by one index build."""

    __tablename__ = "chunks"
    __table_args__ = (
        Index(
            "uq_chunks_build_document_position",
            "index_build_id",
            "document_id",
            "chunk_index",
            unique=True,
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    index_build_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("index_builds.id", ondelete="CASCADE")
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE")
    )
    parent_chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int]
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    token_count: Mapped[int]
    # Source references: pages, headings, block range, character span, warnings.
    meta: Mapped[dict] = mapped_column("metadata", JSONB, default=dict, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Stemmed words of header and content for BM25; PostgreSQL keeps it up to date.
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english'::regconfig, "
            "coalesce(metadata ->> 'context_prefix', '') || ' ' || content)",
            persisted=True,
        ),
        deferred=True,
    )


# Builds made before roles existed have none: they count as plain chunks.
CHUNK_ROLE = func.coalesce(Chunk.meta["role"].astext, "chunk")


class ChunkEmbedding(Base):
    """The vector of a searchable chunk (parents have none)."""

    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        Index(
            "ix_chunk_embeddings_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True
    )
    index_build_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("index_builds.id", ondelete="CASCADE"), index=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS))


class QueryRun(Base):
    """One question asked, with everything needed to explain the answer later."""

    __tablename__ = "query_runs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    index_build_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("index_builds.id", ondelete="CASCADE"), index=True
    )
    query: Mapped[str] = mapped_column(Text)
    status: Mapped[JobStatus] = mapped_column(_enum(JobStatus, "status"))
    error_details: Mapped[str | None] = mapped_column(Text)

    # The result
    answer: Mapped[str | None] = mapped_column(Text)
    abstained: Mapped[bool] = mapped_column(default=False)
    citations: Mapped[list] = mapped_column(JSONB, default=list)
    warnings: Mapped[list] = mapped_column(JSONB, default=list)

    # What produced it
    config: Mapped[dict] = mapped_column(JSONB)  # every query setting, defaults included
    chat_model: Mapped[str] = mapped_column(String(100))
    chat_model_revision: Mapped[str | None] = mapped_column(String(100))
    prompt_version: Mapped[str] = mapped_column(String(20))
    embedding_model: Mapped[str] = mapped_column(String(100))
    embedding_revision: Mapped[str | None] = mapped_column(String(100))
    app_version: Mapped[str] = mapped_column(String(20))

    # What it cost
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    finish_reason: Mapped[str | None] = mapped_column(String(20))
    latency_ms: Mapped[int]
    stages: Mapped[list] = mapped_column(JSONB, default=list)  # timing and details per step

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RetrievalResult(Base):
    """A chunk retrieved during a run: its rank, score and whether the model saw it.

    The chunk's text is not copied here, and deleting a document removes it from old runs.
    """

    __tablename__ = "retrieval_results"

    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("query_runs.id", ondelete="CASCADE"), primary_key=True
    )
    rank: Mapped[int] = mapped_column(primary_key=True)
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="SET NULL"), index=True
    )
    score: Mapped[float]  # from the last stage that ordered the results
    scores: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # every stage
    source_number: Mapped[int | None]  # the [n] in the context; None if left out
    excluded_reason: Mapped[str | None] = mapped_column(String(50))
    # What the model was given for this result, after expansion and compression.
    # The text is cleared when the document is deleted.
    context_text: Mapped[str | None] = mapped_column(Text)
    context_chunk_ids: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")


class Pipeline(Base):
    """A saved query configuration. Rows never change: an edit adds a new version."""

    __tablename__ = "pipelines"
    __table_args__ = (Index("uq_pipelines_name_version", "name", "version", unique=True),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100))
    version: Mapped[int] = mapped_column(default=1)
    config: Mapped[dict] = mapped_column(JSONB)  # every setting, defaults included
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Dataset(Base):
    """A set of questions with ground truth. Locked once an evaluation has used it."""

    __tablename__ = "datasets"
    __table_args__ = (Index("uq_datasets_name_version", "name", "version", unique=True),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100))
    version: Mapped[int] = mapped_column(default=1)
    description: Mapped[str | None] = mapped_column(Text)
    locked: Mapped[bool] = mapped_column(default=False, server_default="false")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DatasetItem(Base):
    """One question and what a good result looks like."""

    __tablename__ = "dataset_items"
    __table_args__ = (Index("uq_dataset_items_position", "dataset_id", "position", unique=True),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    position: Mapped[int]
    question: Mapped[str] = mapped_column(Text)
    reference_answer: Mapped[str | None] = mapped_column(Text)
    relevant_documents: Mapped[list] = mapped_column(JSONB, default=list)  # filenames or ids
    relevant_passages: Mapped[list] = mapped_column(JSONB, default=list)  # text snippets
    answerable: Mapped[bool] = mapped_column(default=True)
    question_type: Mapped[str | None] = mapped_column(String(50))
    difficulty: Mapped[str | None] = mapped_column(String(20))
    meta: Mapped[dict] = mapped_column("metadata", JSONB, default=dict)


class Experiment(Base):
    """A named comparison of several pipelines on one dataset."""

    __tablename__ = "experiments"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100))
    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id"), index=True)
    variants: Mapped[list] = mapped_column(JSONB)  # [{label, pipeline_id, index_build_id}]
    config: Mapped[dict] = mapped_column(JSONB)  # EvaluationConfig
    allow_different_corpus: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Evaluation(Base):
    """One pipeline run against every question of a dataset."""

    __tablename__ = "evaluations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    experiment_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    label: Mapped[str] = mapped_column(String(100))
    collection_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    index_build_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("index_builds.id", ondelete="CASCADE")
    )
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id"), index=True)
    pipeline_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("pipelines.id"))
    status: Mapped[JobStatus] = mapped_column(_enum(JobStatus, "status"), default=JobStatus.QUEUED)
    error_details: Mapped[str | None] = mapped_column(Text)
    # Everything needed to reproduce it, frozen when it was created.
    pipeline_config: Mapped[dict] = mapped_column(JSONB)
    config: Mapped[dict] = mapped_column(JSONB)  # EvaluationConfig
    snapshot: Mapped[dict] = mapped_column(JSONB)  # corpus, chunking, models, versions
    summary: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EvaluationResult(Base):
    """The outcome of one question in one evaluation."""

    __tablename__ = "evaluation_results"

    evaluation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evaluations.id", ondelete="CASCADE"), primary_key=True
    )
    item_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("dataset_items.id", ondelete="CASCADE"), primary_key=True
    )
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("query_runs.id", ondelete="SET NULL"), index=True
    )
    error: Mapped[str | None] = mapped_column(Text)
    metrics: Mapped[dict] = mapped_column(JSONB, default=dict)
    # Retrieval metrics at every k, so k can be changed without running again.
    metrics_by_k: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    failures: Mapped[list] = mapped_column(JSONB, default=list)  # why it needs a look
    judge_reason: Mapped[str | None] = mapped_column(Text)
