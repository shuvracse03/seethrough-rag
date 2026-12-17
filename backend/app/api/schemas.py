"""Shapes of the API's request and response bodies."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.db.models import DocumentStatus, JobStatus
from app.rag.config import (
    ContextSettings,
    GenerationSettings,
    StrategyChoice,
    TransformationChoice,
)

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class CollectionCreate(BaseModel):
    """Body for creating a collection."""

    model_config = ConfigDict(extra="forbid")

    name: Name
    description: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CollectionUpdate(BaseModel):
    """Body for updating a collection; only the fields sent are changed."""

    model_config = ConfigDict(extra="forbid")

    name: Name | None = None
    description: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def no_null_for_required(self) -> "CollectionUpdate":
        """Name and metadata may be omitted but not set to null."""
        for field in ("name", "metadata"):
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"{field} cannot be null")
        return self


class CollectionOut(BaseModel):
    """A collection as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    metadata: dict[str, Any] = Field(validation_alias="meta")
    created_at: datetime
    updated_at: datetime


class DocumentOut(BaseModel):
    """A document as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    collection_id: uuid.UUID
    filename: str
    mime_type: str
    file_size: int
    checksum: str
    status: DocumentStatus
    version: int
    parser_name: str | None
    parser_version: str | None
    chunking_config: dict[str, Any] | None
    error_details: str | None
    created_at: datetime
    updated_at: datetime


class JobOut(BaseModel):
    """A background job as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    job_type: str
    document_id: uuid.UUID | None
    index_build_id: uuid.UUID | None
    evaluation_id: uuid.UUID | None
    status: JobStatus
    attempts: int
    error_details: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class UploadOut(BaseModel):
    """Answer to an upload: the new document and its job."""

    document_id: uuid.UUID
    job_id: uuid.UUID
    document: DocumentOut
    job: JobOut


class ChunkingRequest(BaseModel):
    """Which chunking strategy to use, and its settings."""

    model_config = ConfigDict(extra="forbid")

    strategy: str | None = None  # default: recursive
    parameters: dict[str, Any] | None = None


class IndexBuildCreate(BaseModel):
    """Body for creating an index build; may be left out entirely."""

    model_config = ConfigDict(extra="forbid")

    chunking: ChunkingRequest | None = None


class IndexBuildOut(BaseModel):
    """An index build as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    collection_id: uuid.UUID
    status: JobStatus
    chunking_strategy: str
    chunking_config: dict[str, Any]
    embedding_model: str
    embedding_revision: str | None
    embedding_dimensions: int
    distance_metric: str
    is_active: bool
    error_details: str | None
    created_at: datetime
    updated_at: datetime


class IndexBuildDocumentOut(BaseModel):
    """Outcome of one document within a build."""

    model_config = ConfigDict(from_attributes=True)

    document_id: uuid.UUID
    checksum: str
    status: JobStatus
    chunk_count: int
    warnings: list[str]
    error_details: str | None


class IndexBuildDetail(IndexBuildOut):
    """A build together with its documents."""

    documents: list[IndexBuildDocumentOut]


class IndexBuildCreated(BaseModel):
    """Answer to creating a build: the build and its job."""

    index_build_id: uuid.UUID
    job_id: uuid.UUID
    index_build: IndexBuildOut
    job: JobOut


class IndexBuildStats(BaseModel):
    """Chunk counts and sizes of a build."""

    index_build_id: uuid.UUID
    chunk_count: int
    parent_count: int
    document_count: int
    total_tokens: int
    min_tokens: int | None
    max_tokens: int | None
    average_tokens: float | None
    embedding_model: str
    embedding_revision: str | None
    embedding_dimensions: int
    distance_metric: str


class ChunkOut(BaseModel):
    """A chunk as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    index_build_id: uuid.UUID
    document_id: uuid.UUID
    collection_id: uuid.UUID
    parent_chunk_id: uuid.UUID | None
    chunk_index: int
    content: str
    content_hash: str
    token_count: int
    metadata: dict[str, Any] = Field(validation_alias="meta")
    created_at: datetime


class ChunkNeighbors(BaseModel):
    """The chunks around one chunk."""

    previous: ChunkOut | None
    next: ChunkOut | None
    parent: ChunkOut | None
    children: list[ChunkOut]


class QueryRequest(BaseModel):
    """A question for a collection. Every setting is optional."""

    model_config = ConfigDict(extra="forbid")

    collection_id: uuid.UUID
    index_build_id: uuid.UUID | None = None  # default: the active or newest build
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    query_transformations: list[TransformationChoice] = Field(default_factory=list)
    retrieval: StrategyChoice = Field(default_factory=StrategyChoice)
    reranking: StrategyChoice = Field(default_factory=StrategyChoice)
    context: ContextSettings = Field(default_factory=ContextSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    debug: bool = False


class Citation(BaseModel):
    """The source behind one [n] marker in an answer."""

    number: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    page: int | None
    pages: list[int]


class QueryMetrics(BaseModel):
    """What a query cost."""

    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None


class RetrievedChunk(BaseModel):
    """A retrieved chunk and what happened to it."""

    rank: int
    score: float
    scores: dict[str, float]
    source_number: int | None
    excluded_reason: str | None
    context_text: str | None
    context_chunk_ids: list[uuid.UUID]
    chunk_id: uuid.UUID | None
    document_id: uuid.UUID | None
    document_name: str | None
    pages: list[int]
    headings: list[str]
    content: str | None


class Stage(BaseModel):
    """One timed step of a run."""

    name: str
    duration_ms: int
    details: dict[str, Any]


class QueryResponse(BaseModel):
    """The answer to a question. `retrieval` and `stages` are filled when debugging."""

    run_id: uuid.UUID
    index_build_id: uuid.UUID
    answer: str
    abstained: bool
    citations: list[Citation]
    warnings: list[str]
    metrics: QueryMetrics
    trace_url: str
    retrieval: list[RetrievedChunk] | None = None
    stages: list[Stage] | None = None


class RunOut(BaseModel):
    """A saved run as returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    collection_id: uuid.UUID
    index_build_id: uuid.UUID
    query: str
    status: JobStatus
    error_details: str | None
    answer: str | None
    abstained: bool
    citations: list[Citation]
    warnings: list[str]
    config: dict[str, Any]
    chat_model: str
    chat_model_revision: str | None
    prompt_version: str
    embedding_model: str
    embedding_revision: str | None
    app_version: str
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None
    latency_ms: int
    created_at: datetime


class RunTrace(BaseModel):
    """A run step by step."""

    run_id: uuid.UUID
    query: str
    status: JobStatus
    latency_ms: int
    stages: list[Stage]
    retrieval: list[RetrievedChunk]
    answer: str | None
    citations: list[Citation]
    error_details: str | None


class Page[T](BaseModel):
    """One page of a list, with the total number of items."""

    items: list[T]
    total: int
    limit: int
    offset: int
