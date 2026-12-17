"""Celery configuration (the queue that feeds the worker)."""

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "enterprise_rag",
    broker=settings.redis_url,
    include=["app.workers.tasks"],
)
celery_app.conf.update(
    task_default_queue=settings.celery_queue,
    task_ignore_result=True,  # job state lives in PostgreSQL
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    # One job at a time. Each extra process loads its own parsing and reranking
    # models (gigabytes), which left too little memory for the chat model.
    worker_concurrency=1,
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        "socket_connect_timeout": 3,
        "socket_timeout": 10,
        "visibility_timeout": 48 * 60 * 60,
    },
)
