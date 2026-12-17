"""Evaluation endpoints."""

import uuid

from fastapi import APIRouter

from app.api.dependencies import DbSession
from app.api.schemas_evaluation import EvaluationCreate, EvaluationOut, ResultOut
from app.rag.config import QuerySettings
from app.services import evaluation_service, pipeline_service

router = APIRouter(prefix="/evaluations", tags=["evaluations"])


def evaluation_out(db, evaluation) -> EvaluationOut:
    """An evaluation with its progress."""
    result = EvaluationOut.model_validate(evaluation)
    result.completed_questions = evaluation_service.completed_count(db, evaluation.id)
    return result


@router.post("", response_model=EvaluationOut, status_code=202)
def create_evaluation(body: EvaluationCreate, db: DbSession):
    """Run one pipeline against a dataset, in the background."""
    if body.pipeline_id:
        pipeline = pipeline_service.get(db, body.pipeline_id)
        config, label = pipeline.config, f"{pipeline.name} v{pipeline.version}"
    else:
        config = pipeline_service.resolve_config(body.config or QuerySettings())
        label = config["retrieval"]["strategy"]
    evaluation = evaluation_service.create(
        db,
        label=body.label or label,
        collection_id=body.collection_id,
        index_build_id=body.index_build_id,
        dataset_id=body.dataset_id,
        pipeline_config=config,
        pipeline_id=body.pipeline_id,
        config=body.evaluation,
    )
    evaluation_service.queue(db, [evaluation])
    db.refresh(evaluation)
    return evaluation_out(db, evaluation)


@router.get("/{evaluation_id}", response_model=EvaluationOut)
def get_evaluation(evaluation_id: uuid.UUID, db: DbSession):
    """Status, progress and totals."""
    return evaluation_out(db, evaluation_service.get(db, evaluation_id))


@router.get("/{evaluation_id}/results", response_model=list[ResultOut])
def get_results(evaluation_id: uuid.UUID, db: DbSession):
    """Every question with its answer and metrics."""
    return evaluation_service.results(db, evaluation_id)


@router.get("/{evaluation_id}/failures", response_model=list[ResultOut])
def get_failures(evaluation_id: uuid.UUID, db: DbSession):
    """Only the questions that failed or scored badly."""
    return [r for r in evaluation_service.results(db, evaluation_id) if r["failures"]]
