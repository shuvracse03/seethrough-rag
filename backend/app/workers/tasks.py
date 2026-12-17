"""The Celery tasks: thin wrappers around the ingestion service."""

import uuid

from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.ingestion.embeddings.factory import get_embedding_model
from app.providers.llm.ollama import OllamaChat
from app.services import ingestion_service
from app.storage.local import LocalStorage
from app.workers.celery_app import celery_app


@celery_app.task(name="ingest_document")
def ingest_document(job_id: str) -> None:
    """Verify an uploaded file."""
    storage = LocalStorage(get_settings().storage_dir)
    with get_sessionmaker()() as db:
        ingestion_service.process(db, storage, uuid.UUID(job_id))


@celery_app.task(name="build_index")
def build_index(job_id: str) -> None:
    """Run an index build."""
    storage = LocalStorage(get_settings().storage_dir)
    with get_sessionmaker()() as db:
        llm = OllamaChat(get_settings().ollama_url)
        ingestion_service.build_index(db, storage, get_embedding_model(), llm, uuid.UUID(job_id))


@celery_app.task(name="evaluate")
def evaluate(job_id: str) -> None:
    """Run an evaluation."""
    settings = get_settings()
    with get_sessionmaker()() as db:
        llm = OllamaChat(settings.ollama_url, settings.chat_timeout_seconds)
        ingestion_service.evaluate(db, get_embedding_model(), llm, uuid.UUID(job_id))
