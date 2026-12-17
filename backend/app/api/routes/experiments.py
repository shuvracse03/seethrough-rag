"""Experiment endpoints."""

import json
import uuid
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import Response

from app.api.dependencies import DbSession, Limit, Offset
from app.api.routes.evaluations import evaluation_out
from app.api.schemas import Page
from app.api.schemas_evaluation import (
    CompareRequest,
    ExperimentCreate,
    ExperimentDetail,
    ExperimentOut,
    ExperimentStarted,
)
from app.evaluation.comparison import to_csv
from app.services import experiment_service

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post("", response_model=ExperimentOut, status_code=201)
def create_experiment(body: ExperimentCreate, db: DbSession):
    """Define a comparison. Start it with /run."""
    return experiment_service.create(
        db,
        body.name,
        body.collection_id,
        body.dataset_id,
        [variant.model_dump() for variant in body.variants],
        body.evaluation,
        body.allow_different_corpus,
    )


@router.post("/compare")
def compare_evaluations(body: CompareRequest, db: DbSession) -> dict:
    """Compare any finished evaluations of the same dataset."""
    return experiment_service.compare(db, body.evaluation_ids, body.allow_different_corpus)


@router.get("", response_model=Page[ExperimentOut])
def list_experiments(db: DbSession, limit: Limit = 50, offset: Offset = 0):
    """List experiments."""
    items, total = experiment_service.list_page(db, limit, offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{experiment_id}", response_model=ExperimentDetail)
def get_experiment(experiment_id: uuid.UUID, db: DbSession):
    """Definition and the progress of the latest run."""
    experiment = experiment_service.get(db, experiment_id)
    evaluations = experiment_service.latest_evaluations(db, experiment)
    return {
        **ExperimentOut.model_validate(experiment).model_dump(),
        "evaluations": [evaluation_out(db, e) for e in evaluations],
    }


@router.post("/{experiment_id}/run", response_model=ExperimentStarted, status_code=202)
def run_experiment(experiment_id: uuid.UUID, db: DbSession):
    """Queue one evaluation per variant."""
    evaluations = experiment_service.start(db, experiment_id)
    return {"evaluation_ids": [e.id for e in evaluations]}


@router.get("/{experiment_id}/results")
def get_experiment_results(experiment_id: uuid.UUID, db: DbSession) -> dict:
    """Totals per variant and per-question differences from the baseline."""
    return experiment_service.results(db, experiment_id)


@router.get("/{experiment_id}/report")
def download_report(
    experiment_id: uuid.UUID, db: DbSession, format: Literal["json", "csv"] = "json"
) -> Response:
    """The results as a file."""
    comparison = experiment_service.results(db, experiment_id)
    if format == "csv":
        content, media_type = to_csv(comparison), "text/csv"
    else:
        content, media_type = json.dumps(comparison, indent=2), "application/json"
    name = f"experiment-{experiment_id}.{format}"
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )
