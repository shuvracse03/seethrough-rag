"""BM25 retrieval: ranks chunks by the words they share with the question.

PostgreSQL splits the text into stemmed words (the `search_vector` column); the
BM25 formula itself is in the query below, because PostgreSQL's own ranking
functions are not BM25.

- A rare word counts for more than a common one.
- Repeating a word helps less and less (`k1`).
- Long chunks are penalised (`b`). The chunk's token count is used as its length.

Every chunk of the build is scored on each query, which suits thousands of
chunks, not millions.
"""

from pydantic import Field
from sqlalchemy import select, text

from app.db.models import Chunk
from app.rag.config import Settings
from app.rag.retrieval.base import Candidate, SearchRequest, number_ranks


class Bm25Settings(Settings):
    """The two constants of the BM25 formula."""

    k1: float = Field(1.2, ge=0, le=3, description="How much repeated words add")
    b: float = Field(0.75, ge=0, le=1, description="How strongly long chunks are penalised")


class Bm25Params(Bm25Settings):
    """Settings of the `bm25` strategy."""

    top_k: int = Field(5, ge=1, le=50, description="Number of chunks to return")


BM25_QUERY = text(
    """
    WITH terms AS (
        SELECT unnest(tsvector_to_array(to_tsvector('english', :query))) AS term
    ),
    searchable AS (
        SELECT id, token_count, search_vector
        FROM chunks
        WHERE index_build_id = :build_id
          AND coalesce(metadata ->> 'role', 'chunk') <> 'parent'
    ),
    corpus AS (
        SELECT count(*) AS size, avg(token_count) AS average_length FROM searchable
    ),
    matches AS (  -- one row per (chunk, question word found in it)
        SELECT searchable.id, searchable.token_count, entry.lexeme AS term,
               cardinality(entry.positions) AS frequency
        FROM searchable
        CROSS JOIN LATERAL unnest(searchable.search_vector) AS entry
        JOIN terms ON terms.term = entry.lexeme
    ),
    word_counts AS (  -- in how many chunks each word appears
        SELECT term, count(*) AS chunks_with_term FROM matches GROUP BY term
    )
    SELECT matches.id,
           sum(
               ln(1 + (corpus.size - chunks_with_term + 0.5) / (chunks_with_term + 0.5))
               * frequency * (:k1 + 1)
               / (frequency + :k1 * (1 - :b + :b * token_count / corpus.average_length))
           ) AS score
    FROM matches
    JOIN word_counts USING (term)
    CROSS JOIN corpus
    GROUP BY matches.id
    ORDER BY score DESC, matches.id
    LIMIT :limit
    """
)


def search_by_words(request: SearchRequest, settings: Bm25Settings, limit: int) -> list[Candidate]:
    """The `limit` best chunks by BM25. Chunks sharing no word are not returned."""
    rows = request.db.execute(
        BM25_QUERY,
        {
            "query": request.query,
            "build_id": request.index_build_id,
            "k1": settings.k1,
            "b": settings.b,
            "limit": limit,
        },
    ).all()
    ids = [row.id for row in rows]
    chunks = {c.id: c for c in request.db.scalars(select(Chunk).where(Chunk.id.in_(ids)))}
    candidates = number_ranks([Candidate(chunks[row.id], float(row.score)) for row in rows])
    for candidate in candidates:
        candidate.scores = {"bm25_score": candidate.score, "bm25_rank": candidate.rank}
    return candidates


def retrieve_bm25(request: SearchRequest, params: Bm25Params) -> tuple[list[Candidate], dict]:
    """Return the chunks that best match the question's words."""
    return search_by_words(request, params, params.top_k), {}
