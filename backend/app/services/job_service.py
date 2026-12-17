"""Creating, queueing, listing and retrying background jobs."""

import logging
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import (
    BackgroundJob,
    Document,
    DocumentStatus,
    Evaluation,
    IndexBuild,
    JobStatus,
)
from app.workers.dispatch import enqueue_evaluation, enqueue_index_build, enqueue_ingestion

logger = logging.getLogger(__name__)

INGEST_JOB = "ingest_document"
INDEX_JOB = "build_index"
EVALUATION_JOB = "evaluate"
ACTIVE = (JobStatus.QUEUED, JobStatus.RUNNING)


def new_job(db: Session, document: Document) -> BackgroundJob:
    """Add a queued job for the document. The caller commits, then calls dispatch()."""
    document.status = DocumentStatus.QUEUED
    document.error_details = None
    job = BackgroundJob(job_type=INGEST_JOB, document_id=document.id, status=JobStatus.QUEUED)
    db.add(job)
    return job


def new_index_job(db: Session, build: IndexBuild) -> BackgroundJob:
    """Add a queued job for an index build. The caller commits, then dispatches."""
    job = BackgroundJob(job_type=INDEX_JOB, index_build_id=build.id, status=JobStatus.QUEUED)
    db.add(job)
    return job


def new_evaluation_job(db: Session, evaluation: Evaluation) -> BackgroundJob:
    """Add a queued job for an evaluation. The caller commits, then dispatches."""
    job = BackgroundJob(
        job_type=EVALUATION_JOB, evaluation_id=evaluation.id, status=JobStatus.QUEUED
    )
    db.add(job)
    return job


def dispatch(db: Session, job: BackgroundJob) -> None:
    """Publish a committed job. A broker outage leaves it failed and retryable."""
    try:
        if job.job_type == INDEX_JOB:
            enqueue_index_build(job.id)
        elif job.job_type == EVALUATION_JOB:
            enqueue_evaluation(job.id)
        else:
            enqueue_ingestion(job.id)
    except Exception:
        logger.exception("Could not enqueue job %s", job.id)
        message = "Could not reach the job queue; retry this job once it is available"
        job.status = JobStatus.FAILED
        job.error_details = message
        if job.job_type == INDEX_JOB:
            target = db.get(IndexBuild, job.index_build_id)
        elif job.job_type == EVALUATION_JOB:
            target = db.get(Evaluation, job.evaluation_id)
        else:
            target = db.get(Document, job.document_id)
        target.status = type(target.status)("failed")
        target.error_details = message
        db.commit()


def get(db: Session, job_id: uuid.UUID) -> BackgroundJob:
    """Return one job, or raise NotFoundError."""
    job = db.get(BackgroundJob, job_id)
    if job is None:
        raise NotFoundError("Job not found")
    return job


def list_page(
    db: Session,
    limit: int,
    offset: int,
    status: JobStatus | None = None,
    document_id: uuid.UUID | None = None,
) -> tuple[list[BackgroundJob], int]:
    """One page of jobs, newest first, and the total count."""
    query = select(BackgroundJob)
    if status:
        query = query.where(BackgroundJob.status == status)
    if document_id:
        query = query.where(BackgroundJob.document_id == document_id)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    query = query.order_by(BackgroundJob.created_at.desc(), BackgroundJob.id)
    return list(db.scalars(query.limit(limit).offset(offset))), total


def retry(db: Session, job_id: uuid.UUID) -> BackgroundJob:
    """Queue a failed job again."""
    job = db.get(BackgroundJob, job_id, with_for_update=True)
    if job is None:
        raise NotFoundError("Job not found")
    if job.status != JobStatus.FAILED:
        raise ConflictError("Only failed jobs can be retried", status=job.status.value)
    if job.job_type == INDEX_JOB:
        build = db.get(IndexBuild, job.index_build_id, with_for_update=True)
        build.status = JobStatus.QUEUED
        build.error_details = None
    elif job.job_type == EVALUATION_JOB:
        evaluation = db.get(Evaluation, job.evaluation_id, with_for_update=True)
        evaluation.status = JobStatus.QUEUED
        evaluation.error_details = None
    else:
        document = db.get(Document, job.document_id, with_for_update=True)
        if document.status == DocumentStatus.DELETED:
            raise ConflictError("The document has been deleted")
        if has_active_job(db, document.id):
            raise ConflictError("The document already has an active job")
        document.status = DocumentStatus.QUEUED
        document.error_details = None
    job.status = JobStatus.QUEUED
    job.error_details = None
    job.started_at = job.finished_at = None
    db.commit()
    dispatch(db, job)
    return job


def has_active_job(db: Session, document_id: uuid.UUID) -> bool:
    """True if the document already has a queued or running job."""
    query = select(BackgroundJob.id).where(
        BackgroundJob.document_id == document_id, BackgroundJob.status.in_(ACTIVE)
    )
    return db.scalar(query.limit(1)) is not None
