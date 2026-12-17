"""Index build endpoints."""

import uuid

from fastapi import APIRouter

from app.api.dependencies import DbSession, Embedder, Limit, Offset
from app.api.schemas import (
    IndexBuildCreate,
    IndexBuildCreated,
    IndexBuildDetail,
    IndexBuildOut,
    IndexBuildStats,
    Page,
)
from app.services import index_build_service

router = APIRouter(tags=["index builds"])


@router.post(
    "/collections/{collection_id}/index-builds",
    status_code=202,
    response_model=IndexBuildCreated,
)
def create_index_build(
    collection_id: uuid.UUID,
    db: DbSession,
    embedder: Embedder,
    body: IndexBuildCreate | None = None,
):
    """Start a build; with no body, the default chunking is used."""
    chunking = body.chunking if body else None
    build, job = index_build_service.create(
        db,
        collection_id,
        chunking.strategy if chunking else None,
        chunking.parameters if chunking else None,
        embedder,
    )
    return {"index_build_id": build.id, "job_id": job.id, "index_build": build, "job": job}


@router.get("/collections/{collection_id}/index-builds", response_model=Page[IndexBuildOut])
def list_index_builds(
    collection_id: uuid.UUID, db: DbSession, limit: Limit = 50, offset: Offset = 0
):
    """List a collection's builds."""
    items, total = index_build_service.list_page(db, collection_id, limit, offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/index-builds/{index_build_id}", response_model=IndexBuildDetail)
def get_index_build(index_build_id: uuid.UUID, db: DbSession):
    """Build status, settings and per-document outcome."""
    build = index_build_service.get(db, index_build_id)
    out = IndexBuildOut.model_validate(build).model_dump()
    return {**out, "documents": index_build_service.documents_of(db, index_build_id)}


@router.get("/index-builds/{index_build_id}/stats", response_model=IndexBuildStats)
def get_index_build_stats(index_build_id: uuid.UUID, db: DbSession):
    """Chunk counts and sizes."""
    return index_build_service.stats(db, index_build_id)


@router.post("/index-builds/{index_build_id}/activate", response_model=IndexBuildOut)
def activate_index_build(index_build_id: uuid.UUID, db: DbSession):
    """Make a build the collection's default."""
    return index_build_service.activate(db, index_build_id)
