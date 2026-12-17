"""Reading chunks for inspection."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.models import CHUNK_ROLE, Chunk, IndexBuild, JobStatus
from app.services import document_service


def default_build(db: Session, document_id: uuid.UUID) -> uuid.UUID | None:
    """The active build holding this document, otherwise the newest successful one."""
    query = (
        select(IndexBuild.id)
        .where(
            IndexBuild.status == JobStatus.SUCCEEDED,
            select(Chunk.id)
            .where(Chunk.index_build_id == IndexBuild.id, Chunk.document_id == document_id)
            .exists(),
        )
        .order_by(IndexBuild.is_active.desc(), IndexBuild.created_at.desc())
        .limit(1)
    )
    return db.scalar(query)


def list_for_document(
    db: Session,
    document_id: uuid.UUID,
    build_id: uuid.UUID | None,
    limit: int,
    offset: int,
    page: int | None = None,
    min_tokens: int | None = None,
    max_tokens: int | None = None,
    role: str | None = None,
):
    """One filtered page of a document's chunks in one build, and the total."""
    document_service.get(db, document_id)
    build_id = build_id or default_build(db, document_id)
    if build_id is None:
        return [], 0
    query = select(Chunk).where(Chunk.document_id == document_id, Chunk.index_build_id == build_id)
    if role is not None:
        query = query.where(CHUNK_ROLE == role)
    if page is not None:
        query = query.where(Chunk.meta["pages"].contains([page]))
    if min_tokens is not None:
        query = query.where(Chunk.token_count >= min_tokens)
    if max_tokens is not None:
        query = query.where(Chunk.token_count <= max_tokens)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    query = query.order_by(Chunk.chunk_index).limit(limit).offset(offset)
    return list(db.scalars(query)), total


def get(db: Session, chunk_id: uuid.UUID) -> Chunk:
    """Return one chunk, or raise NotFoundError."""
    chunk = db.get(Chunk, chunk_id)
    if chunk is None:
        raise NotFoundError("Chunk not found")
    return chunk


def neighbors(db: Session, chunk_id: uuid.UUID) -> dict:
    """The chunk before and after, plus its parent and children."""
    chunk = get(db, chunk_id)
    same_kind = select(Chunk).where(
        Chunk.index_build_id == chunk.index_build_id,
        Chunk.document_id == chunk.document_id,
        CHUNK_ROLE == chunk.meta.get("role", "chunk"),
    )
    previous = db.scalar(
        same_kind.where(Chunk.chunk_index < chunk.chunk_index)
        .order_by(Chunk.chunk_index.desc())
        .limit(1)
    )
    following = db.scalar(
        same_kind.where(Chunk.chunk_index > chunk.chunk_index).order_by(Chunk.chunk_index).limit(1)
    )
    children = select(Chunk).where(Chunk.parent_chunk_id == chunk.id).order_by(Chunk.chunk_index)
    return {
        "previous": previous,
        "next": following,
        "parent": db.get(Chunk, chunk.parent_chunk_id) if chunk.parent_chunk_id else None,
        "children": list(db.scalars(children)),
    }
