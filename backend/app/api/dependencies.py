"""Objects that FastAPI injects into the route functions."""

from typing import Annotated

from fastapi import Depends, Query
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.ingestion.embeddings.base import EmbeddingModel
from app.ingestion.embeddings.factory import get_embedding_model
from app.providers.llm.base import ChatModel
from app.providers.llm.ollama import OllamaChat
from app.storage.local import LocalStorage

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


def get_storage(settings: AppSettings) -> LocalStorage:
    """File storage rooted at the configured folder."""
    return LocalStorage(settings.storage_dir)


Storage = Annotated[LocalStorage, Depends(get_storage)]
Embedder = Annotated[EmbeddingModel, Depends(get_embedding_model)]


def get_chat_model(settings: AppSettings) -> ChatModel:
    """The language model server that answers questions."""
    return OllamaChat(settings.ollama_url, settings.chat_timeout_seconds)


Chat = Annotated[ChatModel, Depends(get_chat_model)]
