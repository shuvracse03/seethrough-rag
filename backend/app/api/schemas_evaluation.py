"""Request and response bodies of pipelines, datasets, evaluations and experiments."""

import uuid
from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.db.models import JobStatus
from app.evaluation.config import EvaluationConfig
from app.evaluation.importer import DatasetItemIn
from app.rag.config import QuerySettings

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class Request(BaseModel):
    """Base of request bodies: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


class Response(BaseModel):
    """Base of responses that are read from database rows."""

    model_config = ConfigDict(from_attributes=True)


class PipelineCreate(Request):
    """A name for a query configuration."""

    name: Name
    config: QuerySettings = Field(default_factory=QuerySettings)


class PipelineUpdate(Request):
    """The whole new configuration."""

    config: QuerySettings


class PipelineOut(Response):
    """A saved pipeline version."""

    id: uuid.UUID
    name: str
    version: int
    config: dict[str, Any]
    created_at: datetime


class PipelinePreview(BaseModel):
    """A configuration with every default filled in, and the stages it will run."""

    config: dict[str, Any]
    stages: list[str]


class DatasetCreate(Request):
    """A new, empty dataset."""

    name: Name
    description: str | None = Field(None, max_length=2000)


class DatasetOut(Response):
    """A dataset version."""

    id: uuid.UUID
    name: str
    version: int
    description: str | None
    locked: bool
    created_at: datetime
    item_count: int = 0


class ItemsAdd(Request):
    """Questions to append."""

    items: list[DatasetItemIn] = Field(min_length=1, max_length=500)


class ItemsAdded(BaseModel):
    """How many were added, and the dataset's new size."""

    added: int
    item_count: int


class DatasetItemOut(Response):
    """One question as stored."""

    id: uuid.UUID
    position: int
    question: str
    reference_answer: str | None
    relevant_documents: list[str]
    relevant_passages: list[str]
    answerable: bool
    question_type: str | None
    difficulty: str | None
    meta: dict[str, Any]


class ValidateRequest(Request):
    """The corpus to check a dataset against."""

    collection_id: uuid.UUID
    index_build_id: uuid.UUID | None = None


class ValidationReport(BaseModel):
    """Problems found in the ground truth."""

    index_build_id: uuid.UUID
    valid: bool
    errors: list[str]
    warnings: list[str]


class EvaluationCreate(Request):
    """One pipeline against one dataset. Give a saved pipeline, a config, or neither."""

    collection_id: uuid.UUID
    index_build_id: uuid.UUID | None = None
    dataset_id: uuid.UUID
    pipeline_id: uuid.UUID | None = None
    config: QuerySettings | None = None
    label: Name | None = None
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @model_validator(mode="after")
    def one_source(self):
        """A saved pipeline and an inline config cannot both be given."""
        if self.pipeline_id and self.config:
            raise ValueError("give pipeline_id or config, not both")
        return self


class EvaluationOut(Response):
    """Status, settings and totals of an evaluation."""

    id: uuid.UUID
    experiment_id: uuid.UUID | None
    label: str
    collection_id: uuid.UUID
    index_build_id: uuid.UUID
    dataset_id: uuid.UUID
    pipeline_id: uuid.UUID | None
    status: JobStatus
    error_details: str | None
    pipeline_config: dict[str, Any]
    config: dict[str, Any]
    snapshot: dict[str, Any]
    summary: dict[str, Any] | None
    created_at: datetime
    finished_at: datetime | None
    completed_questions: int = 0


class ResultOut(BaseModel):
    """One question of an evaluation."""

    item_id: uuid.UUID
    question: str
    reference_answer: str | None
    run_id: uuid.UUID | None
    answer: str | None
    abstained: bool
    citations: list[dict[str, Any]]
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None
    error: str | None
    metrics: dict[str, float]
    metrics_by_k: dict[str, list[float]]  # retrieval metrics at k = 1, 2, ...
    failures: list[str]
    judge_reason: str | None


class Variant(Request):
    """One column of an experiment."""

    label: Name
    pipeline_id: uuid.UUID
    index_build_id: uuid.UUID | None = None  # default: the active or newest build


class ExperimentCreate(Request):
    """Pipelines to compare. The first variant is the baseline."""

    name: Name
    collection_id: uuid.UUID
    dataset_id: uuid.UUID
    variants: list[Variant] = Field(min_length=1, max_length=10)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    allow_different_corpus: bool = False

    @model_validator(mode="after")
    def unique_labels(self):
        """Labels name the columns of the comparison."""
        if len({v.label for v in self.variants}) != len(self.variants):
            raise ValueError("variant labels must be different")
        return self


class ExperimentOut(Response):
    """An experiment's definition."""

    id: uuid.UUID
    name: str
    collection_id: uuid.UUID
    dataset_id: uuid.UUID
    variants: list[dict[str, Any]]
    config: dict[str, Any]
    allow_different_corpus: bool
    created_at: datetime


class ExperimentDetail(ExperimentOut):
    """An experiment with its latest evaluations."""

    evaluations: list[EvaluationOut]


class ExperimentStarted(BaseModel):
    """The evaluations that were queued."""

    evaluation_ids: list[uuid.UUID]


class CompareRequest(Request):
    """Finished evaluations to put side by side; the first is the baseline."""

    evaluation_ids: list[uuid.UUID] = Field(min_length=2, max_length=10)
    allow_different_corpus: bool = False
