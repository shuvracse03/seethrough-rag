"""What the background worker does with a job."""

import logging
import uuid

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.db.models import BackgroundJob, Chunk, Document, DocumentStatus, Evaluation, JobStatus
from app.ingestion.embeddings.base import EmbeddingModel
from app.providers.llm.base import ChatModel
from app.services import evaluation_service, index_build_service
from app.storage.local import LocalStorage

logger = logging.getLogger(__name__)


def claim(db: Session, job_id: uuid.UUID) -> BackgroundJob | None:
    """Mark a job as running. Returns None if it is gone or already finished.

    A "running" job may be claimed again: the queue redelivers it if a worker
    died, and the work is safe to repeat.
    """
    claimed = db.execute(
        update(BackgroundJob)
        .where(
            BackgroundJob.id == job_id,
            BackgroundJob.status.in_((JobStatus.QUEUED, JobStatus.RUNNING)),
        )
        .values(
            status=JobStatus.RUNNING,
            attempts=BackgroundJob.attempts + 1,
            started_at=func.now(),
            updated_at=func.now(),
        )
        .returning(BackgroundJob.id)
    ).scalar_one_or_none()
    db.commit()
    if claimed is None:
        logger.info("Job %s is missing or already finished", job_id)
        return None
    return db.get(BackgroundJob, job_id, populate_existing=True)


def build_index(
    db: Session,
    storage: LocalStorage,
    embedder: EmbeddingModel,
    llm: ChatModel,
    job_id: uuid.UUID,
) -> None:
    """Index-build job: run the build and record the result on the job."""
    job = claim(db, job_id)
    if job is None:
        return
    services = index_build_service.Services(storage, embedder, llm)
    try:
        error = index_build_service.run(db, services, job.index_build_id)
    except Exception:
        logger.exception("Job %s failed", job_id)
        db.rollback()
        error = "Unexpected error; see the worker log"
        index_build_service.finish(db, job.index_build_id, error)

    job = db.get(BackgroundJob, job_id, populate_existing=True)
    if job is None:  # the collection was deleted while the build ran
        return
    _finish_job(job, error)
    db.commit()


def evaluate(db: Session, embedder: EmbeddingModel, llm: ChatModel, job_id: uuid.UUID) -> None:
    """Evaluation job: run it and record the result on the job."""
    job = claim(db, job_id)
    if job is None:
        return
    evaluation_id, error = job.evaluation_id, None
    try:
        evaluation_service.run(db, embedder, llm, evaluation_id)
    except Exception:
        logger.exception("Job %s failed", job_id)
        db.rollback()
        error = "Unexpected error; see the worker log"
        evaluation = db.get(Evaluation, evaluation_id)
        if evaluation:
            evaluation.status, evaluation.error_details = JobStatus.FAILED, error

    job = db.get(BackgroundJob, job_id, populate_existing=True)
    if job is None:  # the collection was deleted while it ran
        return
    _finish_job(job, error)
    db.commit()


def process(db: Session, storage: LocalStorage, job_id: uuid.UUID) -> None:
    """Upload job: confirm that the stored file is intact. Parsing happens in index builds."""
    job = claim(db, job_id)
    if job is None:
        return
    document_id = job.document_id
    error = _verify_stored_file(db, storage, job_id, document_id)

    # Lock and re-read: the document or its collection may have been deleted meanwhile.
    document = db.get(Document, document_id, with_for_update=True, populate_existing=True)
    job = db.get(BackgroundJob, job_id, populate_existing=True)
    if document is None or job is None:
        db.rollback()
        return
    _finish_job(job, error)
    _update_after_verification(db, document, error)
    db.commit()


def _finish_job(job: BackgroundJob, error: str | None) -> None:
    """Set a job's final status."""
    job.status = JobStatus.FAILED if error else JobStatus.SUCCEEDED
    job.error_details = error
    job.finished_at = func.now()


def _verify_stored_file(
    db: Session, storage: LocalStorage, job_id: uuid.UUID, document_id: uuid.UUID
) -> str | None:
    """Return an error message if the stored file is missing or changed."""
    try:
        document = db.get(Document, document_id)
        if document.status == DocumentStatus.DELETED:
            return "Document was deleted before processing"
        if storage.checksum(document.storage_key) != document.checksum:
            return "Stored file does not match its checksum"
    except FileNotFoundError:
        return "Stored file is missing"
    except Exception:
        logger.exception("Job %s failed", job_id)
        db.rollback()
        return "Unexpected error; see the worker log"
    return None


def _update_after_verification(db: Session, document: Document, error: str | None) -> None:
    """Move the document on from "queued", unless an index build already did."""
    if document.status == DocumentStatus.DELETED:
        return
    if not error and document.status != DocumentStatus.QUEUED:
        return
    if error:
        document.status = DocumentStatus.FAILED
    else:
        has_chunks = db.scalar(select(Chunk.id).where(Chunk.document_id == document.id).limit(1))
        # "uploaded" means stored and verified, but not yet part of an index build.
        document.status = DocumentStatus.INDEXED if has_chunks else DocumentStatus.UPLOADED
    document.error_details = error
