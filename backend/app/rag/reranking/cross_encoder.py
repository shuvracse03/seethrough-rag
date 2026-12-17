"""A local cross-encoder, run on the CPU with sentence-transformers."""

from functools import lru_cache

from app.rag.reranking.base import RerankError


@lru_cache(maxsize=2)
def _load(name: str):
    """Load a model once per process; the first use downloads it."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RerankError("Reranking needs: pip install -r requirements-rerank.txt") from exc
    try:
        return CrossEncoder(name, device="cpu")
    except Exception as exc:  # download, disk and format errors all surface here
        raise RerankError(f"Could not load reranker {name}: {exc}") from exc


class CrossEncoderReranker:
    """Reads the question and one chunk together, which is slower but more precise."""

    def __init__(self, name: str) -> None:
        """`name` is a Hugging Face model id."""
        self.name = name

    def revision(self) -> str | None:
        """The model's commit hash, if the library reports it."""
        return getattr(_load(self.name).model.config, "_commit_hash", None)

    def score(self, query: str, texts: list[str], batch_size: int) -> list[float]:
        """Score every (query, text) pair. Long texts are cut to the model's limit."""
        model = _load(self.name)
        try:
            pairs = [(query, text) for text in texts]
            scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        except Exception as exc:
            raise RerankError(f"Reranking failed: {exc}") from exc
        return [float(score) for score in scores]
