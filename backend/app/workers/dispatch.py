"""Putting jobs on the queue (tests replace these functions)."""

import uuid


def enqueue_ingestion(job_id: uuid.UUID) -> None:
    """Queue the verification of an upload."""
    from app.workers.tasks import ingest_document

    # No publish retries: fail fast so the API can record the job as failed.
    ingest_document.apply_async(args=[str(job_id)], retry=False)


def enqueue_index_build(job_id: uuid.UUID) -> None:
    """Queue an index build."""
    from app.workers.tasks import build_index

    build_index.apply_async(args=[str(job_id)], retry=False)


def enqueue_evaluation(job_id: uuid.UUID) -> None:
    """Queue an evaluation."""
    from app.workers.tasks import evaluate

    evaluate.apply_async(args=[str(job_id)], retry=False)
