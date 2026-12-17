"""Dense retrieval: the chunks whose embeddings are closest to the question's."""

from pydantic import Field

from app.ingestion.indexers.pgvector import PgVectorStore
from app.rag.config import Settings
from app.rag.retrieval.base import Candidate, SearchRequest, number_ranks


class DenseParams(Settings):
    """Settings of the `dense` strategy."""

    top_k: int = Field(5, ge=1, le=50, description="Number of chunks to return")
    score_threshold: float | None = Field(
        None, ge=-1, le=1, description="Drop chunks with a lower cosine similarity"
    )


def search_by_vector(
    request: SearchRequest, query_vector: list[float], limit: int
) -> list[Candidate]:
    """The `limit` most similar chunks, best first."""
    matches = PgVectorStore(request.db).search(query_vector, request.index_build_id, limit)
    candidates = number_ranks([Candidate(chunk, similarity) for chunk, similarity in matches])
    for candidate in candidates:
        candidate.scores = {"dense_score": candidate.score, "dense_rank": candidate.rank}
    return candidates


def above_threshold(candidates: list[Candidate], threshold: float | None) -> list[Candidate]:
    """Drop candidates scoring under the threshold, if there is one."""
    if threshold is None:
        return candidates
    return [candidate for candidate in candidates if candidate.score >= threshold]


def retrieve_dense(request: SearchRequest, params: DenseParams) -> tuple[list[Candidate], dict]:
    """Embed the question and return the nearest chunks."""
    query_vector = request.query_vector()
    candidates = search_by_vector(request, query_vector, params.top_k)
    return above_threshold(candidates, params.score_threshold), {}
