"""pgvector adapter. Vectors sit beside the chunks and share the caller's transaction."""

import uuid
from dataclasses import dataclass

from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from app.db.models import Chunk, ChunkEmbedding


@dataclass(frozen=True)
class VectorRecord:
    """One vector with the ids it belongs to."""

    chunk_id: uuid.UUID
    index_build_id: uuid.UUID
    document_id: uuid.UUID
    embedding: list[float]


class PgVectorStore:
    """Stores and searches chunk vectors in PostgreSQL."""

    def __init__(self, db: Session) -> None:
        """Uses the caller's session, so writes share its transaction."""
        self.db = db

    def upsert(self, records: list[VectorRecord]) -> None:
        """Insert or replace vectors."""
        for record in records:
            self.db.merge(ChunkEmbedding(**record.__dict__))
        self.db.flush()

    def vectors(self, chunk_ids: list[uuid.UUID]) -> dict[uuid.UUID, list[float]]:
        """The stored vector of each of the chunks."""
        query = select(ChunkEmbedding.chunk_id, ChunkEmbedding.embedding).where(
            ChunkEmbedding.chunk_id.in_(chunk_ids)
        )
        return {chunk_id: vector for chunk_id, vector in self.db.execute(query)}

    def delete_by_document(self, document_id: uuid.UUID) -> None:
        """Remove all vectors of a document."""
        self.db.execute(delete(ChunkEmbedding).where(ChunkEmbedding.document_id == document_id))

    def search(
        self, query_vector: list[float], index_build_id: uuid.UUID, top_k: int
    ) -> list[tuple[Chunk, float]]:
        """Nearest chunks of one build with cosine similarity, best first."""
        # Without iterative scans, an HNSW search filtered by build can return too few rows.
        self.db.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        distance = ChunkEmbedding.embedding.cosine_distance(query_vector)
        query = (
            select(Chunk, distance)
            .join(ChunkEmbedding, ChunkEmbedding.chunk_id == Chunk.id)
            .where(ChunkEmbedding.index_build_id == index_build_id)
            .order_by(distance)
            .limit(top_k)
        )
        return [(chunk, 1 - value) for chunk, value in self.db.execute(query)]
