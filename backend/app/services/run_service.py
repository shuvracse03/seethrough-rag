"""Reading saved query runs."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.models import Chunk, Document, QueryRun, RetrievalResult


def get(db: Session, run_id: uuid.UUID) -> QueryRun:
    """Return one run, or raise NotFoundError."""
    run = db.get(QueryRun, run_id)
    if run is None:
        raise NotFoundError("Run not found")
    return run


def list_page(
    db: Session, limit: int, offset: int, collection_id: uuid.UUID | None = None
) -> tuple[list[QueryRun], int]:
    """One page of runs, newest first, and the total count."""
    query = select(QueryRun)
    if collection_id:
        query = query.where(QueryRun.collection_id == collection_id)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    query = query.order_by(QueryRun.created_at.desc(), QueryRun.id)
    return list(db.scalars(query.limit(limit).offset(offset))), total


def retrieval(db: Session, run_id: uuid.UUID) -> list[dict]:
    """Every retrieved chunk of a run, by rank.

    `content` is None if the document has been deleted since the run.
    """
    get(db, run_id)
    rows = db.execute(
        select(RetrievalResult, Chunk, Document.filename)
        .outerjoin(Chunk, Chunk.id == RetrievalResult.chunk_id)
        .outerjoin(Document, Document.id == Chunk.document_id)
        .where(RetrievalResult.run_id == run_id)
        .order_by(RetrievalResult.rank)
    )
    return [
        {
            "rank": result.rank,
            "score": result.score,
            "scores": result.scores,
            "source_number": result.source_number,
            "excluded_reason": result.excluded_reason,
            "context_text": result.context_text,
            "context_chunk_ids": result.context_chunk_ids,
            "chunk_id": result.chunk_id,
            "document_id": chunk.document_id if chunk else None,
            "document_name": filename,
            "pages": chunk.meta.get("pages", []) if chunk else [],
            "headings": chunk.meta.get("headings", []) if chunk else [],
            "content": chunk.content if chunk else None,
        }
        for result, chunk, filename in rows
    ]


def context(db: Session, run_id: uuid.UUID) -> list[dict]:
    """What the model was given (`context_text`), in the order of the [n] numbers."""
    used = [item for item in retrieval(db, run_id) if item["source_number"] is not None]
    return sorted(used, key=lambda item: item["source_number"])
