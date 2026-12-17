"""Fixed-size chunking: equal windows, the baseline strategy."""

from typing import Literal

from pydantic import Field, model_validator

from app.ingestion.chunkers.base import (
    MAX_EMBED_TOKENS,
    Chunk,
    ChunkContext,
    ChunkParams,
    SourceText,
)


class FixedParams(ChunkParams):
    """Settings of the `fixed` strategy."""

    chunk_size: int = Field(512, ge=16, le=8000, description="Maximum size of a chunk")
    chunk_overlap: int = Field(64, ge=0, description="Amount repeated from the previous chunk")
    unit: Literal["tokens", "characters"] = "tokens"

    @model_validator(mode="after")
    def check(self) -> "FixedParams":
        """Reject settings that contradict each other."""
        if self.unit == "tokens" and self.chunk_size > MAX_EMBED_TOKENS:
            raise ValueError(f"chunk_size cannot exceed {MAX_EMBED_TOKENS} tokens")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


def chunk_fixed(source: SourceText, params: FixedParams, context: ChunkContext) -> list[Chunk]:
    """Cut the text into equal windows of tokens or characters."""
    size, overlap = params.chunk_size, params.chunk_overlap
    length = len(source.text)
    if params.unit == "tokens":
        spans = source.token_windows(0, length, size, overlap)
    else:
        spans = []
        for start in range(0, length, size - overlap):
            spans.append((start, min(start + size, length)))
            if start + size >= length:
                break
    return [c for start, end in spans if (c := source.chunk(start, end))]
