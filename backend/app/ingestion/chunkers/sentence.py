"""Sentence-based chunking: groups of whole sentences."""

import re

from pydantic import Field, model_validator

from app.ingestion.chunkers.base import (
    MAX_EMBED_TOKENS,
    Chunk,
    ChunkContext,
    ChunkParams,
    SourceText,
)

_END = re.compile(r"[.!?]+[\"')\]]*\s+|[。！？।]\s*")
_ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|Prof|Fig|No|St|Inc|Ltd)|\b[A-Z])\.\s*$"
)


class SentenceParams(ChunkParams):
    """Settings of the `sentence` strategy."""

    sentences_per_chunk: int = Field(8, ge=1, le=200)
    overlap_sentences: int = Field(1, ge=0)
    max_chunk_size: int = Field(512, ge=16, le=MAX_EMBED_TOKENS, description="Token cap")

    @model_validator(mode="after")
    def check(self) -> "SentenceParams":
        """Reject settings that contradict each other."""
        if self.overlap_sentences >= self.sentences_per_chunk:
            raise ValueError("overlap_sentences must be smaller than sentences_per_chunk")
        return self


def split_sentences(source: SourceText) -> list[tuple[int, int]]:
    """Character spans of all sentences; table and code lines count as sentences."""
    spans = []
    for block, offset in zip(source.blocks, source.block_starts, strict=True):
        if block.type in ("table", "code"):  # one unit per line
            pieces, position = [], 0
            for line in block.text.splitlines(keepends=True):
                pieces.append((position, position + len(line)))
                position += len(line)
        else:
            pieces, position = [], 0
            for match in _END.finditer(block.text):
                if _ABBREVIATION.search(block.text[position : match.end()]):
                    continue
                pieces.append((position, match.end()))
                position = match.end()
            if position < len(block.text):
                pieces.append((position, len(block.text)))
        spans += [(offset + a, offset + b) for a, b in pieces if block.text[a:b].strip()]
    return spans


def chunk_sentences(
    source: SourceText, params: SentenceParams, context: ChunkContext
) -> list[Chunk]:
    """Group sentences, up to a sentence count and a token cap."""
    units: list[tuple[int, int, list[str]]] = []
    for start, end in split_sentences(source):
        if source.count_tokens_between(start, end) <= params.max_chunk_size:
            units.append((start, end, []))
            continue
        note = "A sentence exceeded max_chunk_size and was split"
        for left, right in source.token_windows(start, end, params.max_chunk_size, 0):
            units.append((left, right, [note]))

    chunks = []
    first = 0
    while first < len(units):
        last = first + 1
        while (
            last < len(units)
            and last - first < params.sentences_per_chunk
            and source.count_tokens_between(units[first][0], units[last][1])
            <= params.max_chunk_size
        ):
            last += 1
        notes = sorted({note for unit in units[first:last] for note in unit[2]})
        if chunk := source.chunk(units[first][0], units[last - 1][1], notes):
            chunks.append(chunk)
        if last >= len(units):
            break
        first = max(last - params.overlap_sentences, first + 1)
    return chunks
