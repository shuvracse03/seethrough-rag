"""What every retrieval strategy receives and returns."""

import uuid
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.db.models import Chunk
from app.ingestion.embeddings.base import EmbeddingModel


@dataclass
class SearchRequest:
    """One question to be searched in one index build."""

    db: Session
    embedder: EmbeddingModel
    index_build_id: uuid.UUID
    query: str
    is_passage: bool = False  # true for a made-up answer passage (HyDE)

    def query_vector(self) -> list[float]:
        """Embed the query: a passage like a document, a question like a question."""
        if self.is_passage:
            return self.embedder.embed_documents([self.query])[0]
        return self.embedder.embed_query(self.query)


@dataclass
class Candidate:
    """A chunk found for the question.

    `score` is from the last stage that ordered the results, so its scale depends
    on the strategy. `scores` keeps every earlier score and rank by name.
    """

    chunk: Chunk
    score: float
    rank: int = 0  # 1 is the best match
    scores: dict[str, float] = field(default_factory=dict)


def number_ranks(candidates: list[Candidate]) -> list[Candidate]:
    """Set each candidate's rank from its position in the list."""
    for rank, candidate in enumerate(candidates, start=1):
        candidate.rank = rank
    return candidates


def chunk_text(chunk: Chunk) -> str:
    """The chunk's text, with its contextual header if it was indexed with one."""
    header = chunk.meta.get("context_prefix")
    return f"{header}\n{chunk.content}" if header else chunk.content
