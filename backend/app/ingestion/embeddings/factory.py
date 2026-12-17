"""Creates the configured embedding model."""

from app.core.config import get_settings
from app.ingestion.embeddings.base import EmbeddingModel
from app.ingestion.embeddings.ollama import OllamaEmbedding


def get_embedding_model() -> EmbeddingModel:
    """The embedding model named in the settings."""
    settings = get_settings()
    return OllamaEmbedding(
        settings.ollama_url, settings.embedding_model, settings.embedding_dimensions
    )
