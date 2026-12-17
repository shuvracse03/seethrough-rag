"""Document endpoints."""

import uuid

from fastapi import APIRouter, File, Response, UploadFile

from app.api.dependencies import AppSettings, DbSession, Limit, Offset, Storage
from app.api.schemas import DocumentOut, JobOut, Page, UploadOut
from app.db.models import DocumentStatus
from app.services import document_service

router = APIRouter(tags=["documents"])


@router.post("/collections/{collection_id}/documents", status_code=202, response_model=UploadOut)
def upload_document(
    collection_id: uuid.UUID,
    db: DbSession,
    storage: Storage,
    settings: AppSettings,
    file: UploadFile = File(...),
):
    """Upload a file; verification runs in the background."""
    document, job = document_service.upload(
        db, storage, collection_id, file.filename, file.file, settings.max_upload_bytes
    )
    return {"document_id": document.id, "job_id": job.id, "document": document, "job": job}


@router.get("/collections/{collection_id}/documents", response_model=Page[DocumentOut])
def list_documents(
    collection_id: uuid.UUID,
    db: DbSession,
    limit: Limit = 50,
    offset: Offset = 0,
    status: DocumentStatus | None = None,
):
    """List a collection's documents."""
    items, total = document_service.list_page(db, collection_id, limit, offset, status)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: uuid.UUID, db: DbSession):
    """Document details and status."""
    return document_service.get(db, document_id)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, db: DbSession, storage: Storage):
    """Delete a document, its file and its chunks."""
    document_service.delete(db, storage, document_id)
    return Response(status_code=204)


@router.post("/documents/{document_id}/reprocess", status_code=202, response_model=JobOut)
def reprocess_document(document_id: uuid.UUID, db: DbSession):
    """Verify again and parse again at the next build."""
    return document_service.reprocess(db, document_id)
