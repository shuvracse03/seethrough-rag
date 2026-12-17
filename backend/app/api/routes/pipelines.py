"""Saved pipeline endpoints."""

import uuid

from fastapi import APIRouter

from app.api.dependencies import DbSession, Limit, Offset
from app.api.schemas import Page
from app.api.schemas_evaluation import (
    PipelineCreate,
    PipelineOut,
    PipelinePreview,
    PipelineUpdate,
)
from app.rag.config import QuerySettings
from app.services import pipeline_service

router = APIRouter(prefix="/pipelines", tags=["pipelines"])


@router.post("", response_model=PipelineOut, status_code=201)
def create_pipeline(body: PipelineCreate, db: DbSession):
    """Save a query configuration."""
    return pipeline_service.create(db, body.name, body.config)


@router.post("/validate", response_model=PipelinePreview)
@router.post("/preview", response_model=PipelinePreview)
def preview_pipeline(body: QuerySettings):
    """Check a configuration without running it; shows defaults and stages."""
    config = pipeline_service.resolve_config(body)
    return {"config": config, "stages": pipeline_service.planned_stages(config)}


@router.get("", response_model=Page[PipelineOut])
def list_pipelines(db: DbSession, limit: Limit = 50, offset: Offset = 0):
    """List pipelines and their versions."""
    items, total = pipeline_service.list_page(db, limit, offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{pipeline_id}", response_model=PipelineOut)
def get_pipeline(pipeline_id: uuid.UUID, db: DbSession):
    """One pipeline version."""
    return pipeline_service.get(db, pipeline_id)


@router.patch("/{pipeline_id}", response_model=PipelineOut, status_code=201)
def update_pipeline(pipeline_id: uuid.UUID, body: PipelineUpdate, db: DbSession):
    """Create the next version; existing versions never change."""
    return pipeline_service.new_version(db, pipeline_id, body.config)
