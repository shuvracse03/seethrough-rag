"""Background job endpoints."""

import uuid

from fastapi import APIRouter

from app.api.dependencies import DbSession, Limit, Offset
from app.api.schemas import JobOut, Page
from app.db.models import JobStatus
from app.services import job_service

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("", response_model=Page[JobOut])
def list_jobs(
    db: DbSession,
    limit: Limit = 50,
    offset: Offset = 0,
    status: JobStatus | None = None,
    document_id: uuid.UUID | None = None,
):
    """List jobs."""
    items, total = job_service.list_page(db, limit, offset, status, document_id)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: uuid.UUID, db: DbSession):
    """Job status."""
    return job_service.get(db, job_id)


@router.post("/{job_id}/retry", status_code=202, response_model=JobOut)
def retry_job(job_id: uuid.UUID, db: DbSession):
    """Retry a failed job."""
    return job_service.retry(db, job_id)
