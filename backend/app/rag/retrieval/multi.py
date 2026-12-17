"""Search several queries and merge what they find."""

from dataclasses import replace

from app.rag.config import Settings
from app.rag.retrieval.base import Candidate, SearchRequest
from app.rag.retrieval.hybrid import fuse
from app.rag.transformations import SearchQuery

# The usual RRF constant; it only matters when there are several queries.
QUERY_RRF_K = 60


def search_queries(
    request: SearchRequest, queries: list[SearchQuery], retrieve, params: Settings
) -> tuple[list[Candidate], dict]:
    """Run the retrieval strategy once per query.

    One query keeps the strategy's own scores. Several are merged with Reciprocal
    Rank Fusion, so a chunk found by many queries moves up.
    """
    results, per_query = [], []
    for query in queries:
        one = replace(request, query=query.text, is_passage=query.is_passage)
        candidates, extra = retrieve(one, params)
        results.append(candidates)
        per_query.append(
            {
                "query": query.text,
                "origin": query.origin,
                "results": [
                    {"chunk_id": str(c.chunk.id), "score": round(c.score, 4)} for c in candidates
                ],
                **extra,
            }
        )
    if len(results) == 1:
        return results[0], {"queries": per_query}

    lists = [(candidates, 1.0) for candidates in results]
    fused = fuse(lists, QUERY_RRF_K, score_name="query_fusion_score")
    return fused[: params.top_k], {"queries": per_query}
