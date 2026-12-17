"""Inspecting saved query runs."""

import uuid

from fastapi import APIRouter

from app.api.dependencies import DbSession, Limit, Offset
from app.api.schemas import Page, RetrievedChunk, RunOut, RunTrace
from app.services import run_service

router = APIRouter(prefix="/runs", tags=["runs"])


@router.get("", response_model=Page[RunOut])
def list_runs(
    db: DbSession,
    collection_id: uuid.UUID | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
):
    """List runs, newest first."""
    items, total = run_service.list_page(db, limit, offset, collection_id)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{run_id}", response_model=RunOut)
def get_run(run_id: uuid.UUID, db: DbSession):
    """Question, answer, settings, models and cost of one run."""
    return run_service.get(db, run_id)


@router.get("/{run_id}/trace", response_model=RunTrace)
def get_trace(run_id: uuid.UUID, db: DbSession):
    """What happened at each step, and how long it took."""
    run = run_service.get(db, run_id)
    return {
        "run_id": run.id,
        "query": run.query,
        "status": run.status,
        "latency_ms": run.latency_ms,
        "stages": run.stages,
        "retrieval": run_service.retrieval(db, run_id),
        "answer": run.answer,
        "citations": run.citations,
        "error_details": run.error_details,
    }


@router.get("/{run_id}/retrieval", response_model=list[RetrievedChunk])
def get_retrieval(run_id: uuid.UUID, db: DbSession):
    """Retrieved chunks with ranks and scores."""
    return run_service.retrieval(db, run_id)


@router.get("/{run_id}/context", response_model=list[RetrievedChunk])
def get_context(run_id: uuid.UUID, db: DbSession):
    """Only the chunks the model was given."""
    return run_service.context(db, run_id)
