"""Maximal Marginal Relevance: relevant chunks that do not repeat each other.

Chunks are picked one at a time. Each pick maximises
`lambda * similarity to the question - (1 - lambda) * similarity to the picks so far`.
"""

import numpy as np
from pydantic import Field, model_validator

from app.ingestion.indexers.pgvector import PgVectorStore
from app.rag.config import Settings
from app.rag.retrieval.base import Candidate, SearchRequest, number_ranks
from app.rag.retrieval.dense import above_threshold, search_by_vector


class MmrParams(Settings):
    """Settings of the `mmr` strategy."""

    top_k: int = Field(5, ge=1, le=50, description="Number of chunks to return")
    candidate_k: int = Field(20, ge=1, le=100, description="Similar chunks to pick from")
    lambda_mult: float = Field(0.5, ge=0, le=1, description="1 = only relevance, 0 = only variety")
    score_threshold: float | None = Field(
        None, ge=-1, le=1, description="Drop chunks with a lower cosine similarity"
    )

    @model_validator(mode="after")
    def check(self):
        """There must be enough candidates to pick from."""
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k")
        return self


def mmr_order(relevance: list[float], vectors: list, top_k: int, lambda_mult: float) -> list[int]:
    """Positions of the picked items, in the order they were picked."""
    if not relevance:
        return []
    unit = np.array(vectors, dtype=float)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    similarity = unit @ unit.T

    picked: list[int] = []
    remaining = list(range(len(relevance)))
    while remaining and len(picked) < top_k:

        def value(i: int) -> float:
            """Relevance, minus how much item `i` resembles something already picked."""
            redundancy = max((similarity[i][j] for j in picked), default=0.0)
            return lambda_mult * relevance[i] - (1 - lambda_mult) * redundancy

        best = max(remaining, key=value)
        picked.append(best)
        remaining.remove(best)
    return picked


def retrieve_mmr(request: SearchRequest, params: MmrParams) -> tuple[list[Candidate], dict]:
    """Take the most similar chunks, then pick a varied set among them."""
    query_vector = request.query_vector()
    pool = search_by_vector(request, query_vector, params.candidate_k)
    pool = above_threshold(pool, params.score_threshold)

    vectors = PgVectorStore(request.db).vectors([c.chunk.id for c in pool])
    order = mmr_order(
        [c.score for c in pool],
        [vectors[c.chunk.id] for c in pool],
        params.top_k,
        params.lambda_mult,
    )
    return number_ranks([pool[i] for i in order]), {"considered": len(pool)}
