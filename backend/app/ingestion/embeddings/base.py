"""What every embedding provider must offer."""

from typing import Protocol


class EmbeddingError(Exception):
    """The embedding provider failed. The message is shown to API users."""


class EmbeddingModel(Protocol):
    """Turns texts into vectors."""

    name: str
    dimensions: int

    def revision(self) -> str:
        """Identifier of the exact model version in use."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vectors for texts that will be searched."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Vector for a search query."""
        ...
