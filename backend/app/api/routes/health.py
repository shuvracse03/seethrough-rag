"""Liveness and readiness endpoints."""

import logging

from fastapi import APIRouter, Response
from redis import Redis
from sqlalchemy import text

from app.api.dependencies import AppSettings, Chat, DbSession, Embedder

router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)


@router.get("/health")
def health() -> dict[str, str]:
    """The process is up."""
    return {"status": "ok"}


@router.get("/ready")
def ready(
    db: DbSession, settings: AppSettings, embedder: Embedder, llm: Chat, response: Response
) -> dict:
    """Check the database, migrations, Redis and both models."""
    checks = {"database": "ok", "migrations": "ok", "redis": "ok"}
    pgvector = False
    try:
        db.execute(text("SELECT 1"))
        pgvector = bool(
            db.scalar(text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'"))
        )
        if not db.scalar(text("SELECT to_regclass('alembic_version') IS NOT NULL")):
            checks["migrations"] = "not applied"
    except Exception:
        logger.exception("Database readiness check failed")
        checks["database"] = checks["migrations"] = "unavailable"
    try:
        Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2).ping()
    except Exception:
        logger.exception("Redis readiness check failed")
        checks["redis"] = "unavailable"

    try:
        embedder.revision()
        checks["embeddings"] = "ok"
    except Exception:
        logger.exception("Embedding readiness check failed")
        checks["embeddings"] = "unavailable"
    try:
        llm.revision(settings.chat_model)
        checks["chat_model"] = "ok"
    except Exception:
        logger.exception("Chat model readiness check failed")
        checks["chat_model"] = "unavailable"
    if not pgvector:
        checks["pgvector"] = "not installed"

    ok = all(value == "ok" for value in checks.values())
    response.status_code = 200 if ok else 503
    return {"status": "ready" if ok else "not ready", "checks": checks, "pgvector": pgvector}
