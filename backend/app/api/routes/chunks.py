"""Chunk inspection endpoints."""

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Query

from app.api.dependencies import DbSession, Limit, Offset
from app.api.schemas import ChunkNeighbors, ChunkOut, Page
from app.services import chunk_service

router = APIRouter(tags=["chunks"])
Positive = Annotated[int | None, Query(ge=1)]


@router.get("/documents/{document_id}/chunks", response_model=Page[ChunkOut])
def list_chunks(
    document_id: uuid.UUID,
    db: DbSession,
    index_build_id: uuid.UUID | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
    page: Positive = None,
    min_tokens: Positive = None,
    max_tokens: Positive = None,
    role: Literal["chunk", "parent", "child"] | None = None,
):
    """A document's chunks, filtered by page, size or role."""
    items, total = chunk_service.list_for_document(
        db, document_id, index_build_id, limit, offset, page, min_tokens, max_tokens, role
    )
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/chunks/{chunk_id}", response_model=ChunkOut)
def get_chunk(chunk_id: uuid.UUID, db: DbSession):
    """One chunk with its metadata."""
    return chunk_service.get(db, chunk_id)


@router.get("/chunks/{chunk_id}/neighbors", response_model=ChunkNeighbors)
def get_neighbors(chunk_id: uuid.UUID, db: DbSession):
    """Previous, next, parent and child chunks."""
    return chunk_service.neighbors(db, chunk_id)
