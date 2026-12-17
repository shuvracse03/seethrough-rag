"""Re-order candidates by a reranker's scores."""

from pydantic import Field

from app.rag.config import Settings
from app.rag.reranking.base import RerankerModel
from app.rag.retrieval.base import Candidate, chunk_text, number_ranks

# Why a candidate was dropped.
NOT_IN_TOP_K = "not in top_k after reranking"
LOW_RERANK_SCORE = "below reranker score threshold"


class NoRerankingParams(Settings):
    """`none` has no settings."""


class CrossEncoderParams(Settings):
    """Settings of the `cross_encoder` strategy."""

    model: str | None = Field(None, description="Default: the configured reranker")
    candidate_k: int = Field(
        20, ge=1, le=100, description="Chunks retrieved for reranking; the best top_k are kept"
    )
    batch_size: int = Field(16, ge=1, le=64)
    score_threshold: float | None = Field(
        None, description="Drop chunks scoring lower; the scale depends on the model"
    )


def rerank(
    reranker: RerankerModel,
    query: str,
    candidates: list[Candidate],
    top_k: int,
    params: CrossEncoderParams,
) -> tuple[list[Candidate], dict[int, str]]:
    """Order all candidates by the reranker and say which of them are dropped.

    Returns every candidate with its new rank, and {rank: reason} for the dropped
    ones. The rank and score from retrieval are kept in `scores`.
    """
    if not candidates:
        return [], {}
    texts = [chunk_text(candidate.chunk) for candidate in candidates]
    scores = reranker.score(query, texts, params.batch_size)
    for candidate, score in zip(candidates, scores, strict=True):
        candidate.scores.update(
            retrieval_rank=candidate.rank, retrieval_score=candidate.score, rerank_score=score
        )
        candidate.score = score

    ordered = number_ranks(sorted(candidates, key=lambda c: -c.score))
    dropped = {}
    for candidate in ordered:
        if params.score_threshold is not None and candidate.score < params.score_threshold:
            dropped[candidate.rank] = LOW_RERANK_SCORE
        elif candidate.rank > top_k:
            dropped[candidate.rank] = NOT_IN_TOP_K
    return ordered, dropped
