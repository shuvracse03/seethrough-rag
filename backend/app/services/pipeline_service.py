"""Saved query configurations (pipelines)."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import Pipeline
from app.rag.config import QuerySettings
from app.services.query_plan import plan_query


def resolve_config(settings: QuerySettings) -> dict:
    """Validate a configuration and fill in every default. Raises InvalidConfigError."""
    plan = plan_query(settings)
    return {**settings.model_dump(), **plan.config()}


def planned_stages(config: dict) -> list[str]:
    """The stages a resolved configuration will run, in order."""
    stages = [f"query_transformation:{t['strategy']}" for t in config["query_transformations"]]
    stages.append(f"retrieval:{config['retrieval']['strategy']}")
    if config["reranking"]["strategy"] != "none":
        stages.append(f"reranking:{config['reranking']['strategy']}")
    return [*stages, "context", "generation", "citations"]


def create(db: Session, name: str, settings: QuerySettings, version: int = 1) -> Pipeline:
    """Save a configuration."""
    pipeline = Pipeline(name=name, version=version, config=resolve_config(settings))
    db.add(pipeline)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("A pipeline with this name and version already exists") from exc
    return pipeline


def new_version(db: Session, pipeline_id: uuid.UUID, settings: QuerySettings) -> Pipeline:
    """Save changed settings as the next version; the old one stays as it was."""
    old = get(db, pipeline_id)
    latest = db.scalar(select(func.max(Pipeline.version)).where(Pipeline.name == old.name))
    return create(db, old.name, settings, latest + 1)


def get(db: Session, pipeline_id: uuid.UUID) -> Pipeline:
    """Return one pipeline, or raise NotFoundError."""
    pipeline = db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise NotFoundError("Pipeline not found")
    return pipeline


def list_page(db: Session, limit: int, offset: int) -> tuple[list[Pipeline], int]:
    """One page of pipelines by name and version, and the total count."""
    total = db.scalar(select(func.count(Pipeline.id))) or 0
    query = select(Pipeline).order_by(Pipeline.name, Pipeline.version)
    return list(db.scalars(query.limit(limit).offset(offset))), total
