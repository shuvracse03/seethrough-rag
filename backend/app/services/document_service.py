"""Upload, read, delete and reprocess documents."""

import uuid
from typing import BinaryIO

from sqlalchemy import delete as sql_delete
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import (
    BackgroundJob,
    Chunk,
    Document,
    DocumentStatus,
    ParsedDocumentCache,
    RetrievalResult,
)
from app.services import collection_service, file_validation, job_service
from app.storage.local import LocalStorage


def _find_duplicate(db: Session, collection_id: uuid.UUID, checksum: str) -> uuid.UUID | None:
    """ID of a live document with the same content in the collection, if any."""
    return db.scalar(
        select(Document.id).where(
            Document.collection_id == collection_id,
            Document.checksum == checksum,
            Document.status != DocumentStatus.DELETED,
        )
    )


def upload(
    db: Session,
    storage: LocalStorage,
    collection_id: uuid.UUID,
    raw_filename: str | None,
    stream: BinaryIO,
    max_bytes: int,
) -> tuple[Document, BackgroundJob]:
    """Validate and store a file, record it, and queue its verification job."""
    collection_service.get(db, collection_id)
    filename = file_validation.clean_filename(raw_filename)
    mime_type = file_validation.mime_type_for(filename)

    document_id = uuid.uuid4()
    stored = storage.save(stream, collection_id, document_id, max_bytes)
    try:
        file_validation.check_content(filename, stored.head)
        if existing := _find_duplicate(db, collection_id, stored.checksum):
            raise ConflictError("Duplicate document", document_id=str(existing))
        document = Document(
            id=document_id,
            collection_id=collection_id,
            filename=filename,
            mime_type=mime_type,
            file_size=stored.size,
            checksum=stored.checksum,
            storage_key=stored.key,
        )
        db.add(document)
        db.flush()
        job = job_service.new_job(db, document)
        db.commit()
    except IntegrityError as exc:  # lost a race with an identical upload or a collection delete
        db.rollback()
        storage.delete(stored.key)
        raise ConflictError("The upload conflicted with a concurrent change; try again") from exc
    except BaseException:
        db.rollback()
        storage.delete(stored.key)
        raise
    job_service.dispatch(db, job)
    return document, job


def get(db: Session, document_id: uuid.UUID, *, lock: bool = False) -> Document:
    """Return a document that is not deleted. `lock` holds the row until commit."""
    document = db.get(Document, document_id, with_for_update=lock or None)
    if document is None or document.status == DocumentStatus.DELETED:
        raise NotFoundError("Document not found")
    return document


def list_page(
    db: Session,
    collection_id: uuid.UUID,
    limit: int,
    offset: int,
    status: DocumentStatus | None = None,
) -> tuple[list[Document], int]:
    """One page of a collection's documents and the total count."""
    collection_service.get(db, collection_id)
    query = select(Document).where(
        Document.collection_id == collection_id, Document.status != DocumentStatus.DELETED
    )
    if status:
        query = query.where(Document.status == status)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    query = query.order_by(Document.created_at, Document.id)
    return list(db.scalars(query.limit(limit).offset(offset))), total


def delete(db: Session, storage: LocalStorage, document_id: uuid.UUID) -> None:
    """Soft delete: the row and job history stay; file, parser output and chunks go."""
    document = get(db, document_id, lock=True)
    document.status = DocumentStatus.DELETED
    # Lock the chunks first, so a query saving its run waits and cannot slip past.
    chunk_ids = list(
        db.scalars(select(Chunk.id).where(Chunk.document_id == document.id).with_for_update())
    )
    db.execute(
        update(RetrievalResult)
        .where(RetrievalResult.chunk_id.in_(chunk_ids))
        .values(context_text=None)
    )
    db.execute(sql_delete(Chunk).where(Chunk.document_id == document.id))  # vectors cascade
    db.execute(
        sql_delete(ParsedDocumentCache).where(ParsedDocumentCache.document_id == document.id)
    )
    db.commit()
    storage.delete(document.storage_key)


def reprocess(db: Session, document_id: uuid.UUID) -> BackgroundJob:
    """Queue the document again and discard its saved parser output."""
    document = get(db, document_id, lock=True)
    if job_service.has_active_job(db, document.id):
        raise ConflictError("The document already has an active job")
    # Forget the parser output so that the next index build parses the file again.
    db.execute(
        sql_delete(ParsedDocumentCache).where(ParsedDocumentCache.document_id == document.id)
    )
    job = job_service.new_job(db, document)
    db.commit()
    job_service.dispatch(db, job)
    return job
