"""What every reranking model must offer."""

from typing import Protocol


class RerankError(Exception):
    """The reranking model could not be loaded or run."""


class RerankerModel(Protocol):
    """Scores how well each text answers a question."""

    name: str

    def revision(self) -> str | None:
        """Identifier of the exact model version."""
        ...

    def score(self, query: str, texts: list[str], batch_size: int) -> list[float]:
        """One score per text, higher is more relevant."""
        ...
