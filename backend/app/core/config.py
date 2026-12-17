"""Settings, read from environment variables and backend/.env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All configurable values of the backend."""

    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    database_url: str
    redis_url: str = "redis://localhost:6379/5"
    celery_queue: str = "enterprise_rag"
    storage_dir: Path = BACKEND_DIR / "data" / "uploads"
    max_upload_mb: int = 50
    log_level: str = "INFO"
    ollama_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    embedding_dimensions: int = 768  # must match the vector column in the database
    chat_model: str = "qwen2.5:7b-instruct"  # answers queries unless a query names another
    chat_timeout_seconds: int = 600  # generation on a CPU is slow
    # Cross-encoders a query may use; the first is the default.
    reranker_models: list[str] = ["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"]

    @property
    def max_upload_bytes(self) -> int:
        """The upload limit in bytes."""
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """The settings, loaded once per process."""
    return Settings()
