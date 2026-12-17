"""Parent-child chunking: search small pieces, keep their surroundings."""

from typing import Literal

from pydantic import Field, model_validator

from app.ingestion.chunkers.base import (
    MAX_EMBED_TOKENS,
    Chunk,
    ChunkContext,
    ChunkParams,
    SourceText,
)
from app.ingestion.chunkers.recursive import DEFAULT_SEPARATORS, recursive_spans
from app.ingestion.chunkers.sections import sections


class ParentChildParams(ChunkParams):
    """Settings of the `parent_child` strategy."""

    child_size: int = Field(200, ge=16, le=MAX_EMBED_TOKENS)
    child_overlap: int = Field(30, ge=0)
    parent_size: int = Field(1000, ge=32, le=20000, description="Ignored for document scope")
    parent_overlap: int = Field(0, ge=0)
    parent_scope: Literal["section", "document"] = "section"

    @model_validator(mode="after")
    def check(self) -> "ParentChildParams":
        """Reject settings that contradict each other."""
        if self.child_overlap >= self.child_size:
            raise ValueError("child_overlap must be smaller than child_size")
        if self.parent_overlap >= self.parent_size:
            raise ValueError("parent_overlap must be smaller than parent_size")
        if self.parent_scope == "section" and self.child_size >= self.parent_size:
            raise ValueError("child_size must be smaller than parent_size")
        return self


def chunk_parent_child(
    source: SourceText, params: ParentChildParams, context: ChunkContext
) -> list[Chunk]:
    """Return each parent followed by its children."""
    if params.parent_scope == "document":
        parents = [(0, len(source.text))]
    else:
        parents = []
        for section in sections(source):
            start, end = source.block_span(section[0], section[-1])
            parents += recursive_spans(
                source, start, end, params.parent_size, params.parent_overlap, DEFAULT_SEPARATORS
            )

    chunks: list[Chunk] = []
    for start, end in parents:
        parent = source.chunk(start, end)
        if parent is None:
            continue
        parent.role = "parent"
        parent_position = len(chunks)
        chunks.append(parent)
        for left, right in recursive_spans(
            source,
            parent.start_char,
            parent.end_char,
            params.child_size,
            params.child_overlap,
            DEFAULT_SEPARATORS,
        ):
            if child := source.chunk(left, right):
                child.role, child.parent = "child", parent_position
                chunks.append(child)
    return chunks
