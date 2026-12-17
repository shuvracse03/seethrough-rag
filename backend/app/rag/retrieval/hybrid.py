"""Hybrid retrieval: merge dense and BM25 results with Reciprocal Rank Fusion.

RRF uses only the positions in each list, so the two kinds of score never have
to be compared: a chunk gets `weight / (rrf_k + rank)` from every list it is in.
"""

from pydantic import Field, model_validator

from app.rag.retrieval.base import Candidate, SearchRequest, number_ranks
from app.rag.retrieval.bm25 import Bm25Settings, search_by_words
from app.rag.retrieval.dense import search_by_vector


class HybridParams(Bm25Settings):
    """Settings of the `hybrid` strategy."""

    top_k: int = Field(5, ge=1, le=50, description="Number of chunks to return")
    dense_candidates: int = Field(30, ge=1, le=100, description="Taken from dense search")
    bm25_candidates: int = Field(30, ge=1, le=100, description="Taken from BM25")
    rrf_k: int = Field(60, ge=1, le=1000, description="Higher evens out rank differences")
    dense_weight: float = Field(1, ge=0, le=10)
    bm25_weight: float = Field(1, ge=0, le=10)

    @model_validator(mode="after")
    def check(self):
        """At least one of the two lists must count."""
        if self.dense_weight == 0 and self.bm25_weight == 0:
            raise ValueError("dense_weight and bm25_weight cannot both be 0")
        return self


def fuse(
    ranked_lists: list[tuple[list[Candidate], float]], rrf_k: int, score_name: str = "rrf_score"
) -> list[Candidate]:
    """Merge (list, weight) pairs into one list ordered by RRF score.

    A chunk found by several lists appears once. It keeps the other scores from
    all of them; where two lists have a score of the same name, the first wins.
    """
    merged: dict = {}
    for candidates, weight in ranked_lists:
        if weight == 0:
            continue
        for candidate in candidates:
            entry = merged.setdefault(candidate.chunk.id, Candidate(candidate.chunk, 0.0))
            entry.score += weight / (rrf_k + candidate.rank)
            entry.scores = {**candidate.scores, **entry.scores}
    for entry in merged.values():
        entry.scores[score_name] = entry.score
    # Ties are broken by chunk id so that the same question gives the same order.
    ordered = sorted(merged.values(), key=lambda c: (-c.score, str(c.chunk.id)))
    return number_ranks(ordered)


def retrieve_hybrid(request: SearchRequest, params: HybridParams) -> tuple[list[Candidate], dict]:
    """Run both searches, fuse them and keep the best `top_k`."""
    query_vector = request.query_vector()
    dense = search_by_vector(request, query_vector, params.dense_candidates)
    lexical = search_by_words(request, params, params.bm25_candidates)

    fused = fuse([(dense, params.dense_weight), (lexical, params.bm25_weight)], params.rrf_k)
    # The unfused lists go into the trace, so the effect of fusion can be checked.
    details = {"dense_results": _summary(dense), "bm25_results": _summary(lexical)}
    return fused[: params.top_k], details


def _summary(candidates: list[Candidate]) -> list[dict]:
    """Chunk ids and scores of a result list, in order."""
    return [{"chunk_id": str(c.chunk.id), "score": round(c.score, 4)} for c in candidates]
