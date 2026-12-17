"""Semantic chunking: start a new chunk where the meaning changes.

Steps: split into sentences, embed each sentence together with its neighbours,
and cut where two consecutive embeddings are unusually far apart.
"""

import math

from pydantic import Field, model_validator

from app.ingestion.chunkers.base import (
    MAX_EMBED_TOKENS,
    Chunk,
    ChunkContext,
    ChunkParams,
    SourceText,
)
from app.ingestion.chunkers.sentence import split_sentences
from app.ingestion.embeddings.base import EmbeddingModel

Span = tuple[int, int]  # start and end character position


class SemanticParams(ChunkParams):
    """Settings of the `semantic` strategy."""

    min_chunk_size: int = Field(100, ge=0, description="Tokens; smaller groups are merged")
    max_chunk_size: int = Field(512, ge=16, le=MAX_EMBED_TOKENS)
    chunk_overlap: int = Field(0, ge=0)
    breakpoint_percentile: float = Field(
        95, ge=50, le=99.9, description="Split where the distance exceeds this percentile"
    )
    buffer_size: int = Field(1, ge=0, le=10, description="Neighbour sentences embedded together")

    @model_validator(mode="after")
    def check(self) -> "SemanticParams":
        """Reject settings that contradict each other."""
        if self.min_chunk_size >= self.max_chunk_size:
            raise ValueError("min_chunk_size must be smaller than max_chunk_size")
        if self.chunk_overlap >= self.max_chunk_size:
            raise ValueError("chunk_overlap must be smaller than max_chunk_size")
        return self


def chunk_semantic(
    source: SourceText, params: SemanticParams, context: ChunkContext
) -> list[Chunk]:
    """Chunk by topic, keeping every chunk between the minimum and maximum size."""
    # New text per chunk leaves room for the overlap, so size stays within the maximum.
    limit = params.max_chunk_size - params.chunk_overlap

    units = _units_within_limit(source, limit)
    if not units:
        return []

    topic_starts = _find_topic_starts(source, units, params, context.embedder)
    groups = _group_units(source, units, topic_starts, limit)
    groups = _merge_small_groups(source, units, groups, params.min_chunk_size, limit)

    chunks: list[Chunk] = []
    for first_unit, last_unit in groups:
        start = units[first_unit][0]
        if chunks:
            start = source.step_back(start, params.chunk_overlap, after=chunks[-1].start_char)
        if chunk := source.chunk(start, units[last_unit][1]):
            chunks.append(chunk)
    return chunks


def _units_within_limit(source: SourceText, limit: int) -> list[Span]:
    """The smallest pieces that may be grouped, none larger than `limit` tokens."""
    units: list[Span] = []
    for start, end in _meaning_units(source, limit):
        if source.count_tokens_between(start, end) <= limit:
            units.append((start, end))
        else:
            units += source.token_windows(start, end, limit, 0)
    return units


def _meaning_units(source: SourceText, limit: int) -> list[Span]:
    """Sentences, except that tables stay whole and headings stay with what follows."""
    units: list[Span] = []
    heading_start = None  # where a run of headings waiting for its text began
    for start, end in split_sentences(source):
        block = source.block_at(start)
        if block.type == "heading":
            if heading_start is None:
                heading_start = start
            continue
        if heading_start is not None:
            start, heading_start = heading_start, None

        # Table rows arrive one by one; glue rows of the same table together.
        block_start = source.block_starts[source.block_index(start)]
        continues_table = block.type == "table" and units and units[-1][0] >= block_start
        if continues_table and source.count_tokens_between(units[-1][0], end) <= limit:
            units[-1] = (units[-1][0], end)
        else:
            units.append((start, end))

    if heading_start is not None:  # the document ends with a heading
        units.append((heading_start, len(source.text)))
    return units


def _find_topic_starts(
    source: SourceText, units: list[Span], params: SemanticParams, embedder: EmbeddingModel
) -> set[int]:
    """Indexes of the units that begin a new topic."""
    if len(units) < 2:
        return set()

    # Each unit is embedded with `buffer_size` neighbours on both sides, to reduce noise.
    texts = []
    for index, (start, end) in enumerate(units):
        left = units[max(index - params.buffer_size, 0)][0]
        right = units[min(index + params.buffer_size, len(units) - 1)][1]
        if source.count_tokens_between(left, right) > MAX_EMBED_TOKENS:
            left, right = start, end
        texts.append(source.text[left:right])

    vectors = embedder.embed_documents(texts)
    distances = [
        _cosine_distance(current, following)
        for current, following in zip(vectors, vectors[1:], strict=False)
    ]
    threshold = _percentile(distances, params.breakpoint_percentile)
    return {index + 1 for index, distance in enumerate(distances) if distance > threshold}


def _group_units(
    source: SourceText, units: list[Span], topic_starts: set[int], limit: int
) -> list[list[int]]:
    """Group consecutive units into [first, last] pairs, by topic and size."""
    groups = [[0, 0]]
    for index in range(1, len(units)):
        group_start = units[groups[-1][0]][0]
        too_big = source.count_tokens_between(group_start, units[index][1]) > limit
        if index in topic_starts or too_big:
            groups.append([index, index])
        else:
            groups[-1][1] = index
    return groups


def _merge_small_groups(
    source: SourceText,
    units: list[Span],
    groups: list[list[int]],
    min_size: int,
    limit: int,
) -> list[list[int]]:
    """Join a group that is below `min_size` with its neighbour, if the result fits."""

    def size(first_unit: int, last_unit: int) -> int:
        """Tokens from the start of one unit to the end of another."""
        return source.count_tokens_between(units[first_unit][0], units[last_unit][1])

    merged: list[list[int]] = []
    for group in groups:
        if merged:
            previous = merged[-1]
            either_is_small = size(*previous) < min_size or size(*group) < min_size
            if either_is_small and size(previous[0], group[1]) <= limit:
                previous[1] = group[1]
                continue
        merged.append(group)
    return merged


def _cosine_distance(first: list[float], second: list[float]) -> float:
    """0 for vectors pointing the same way, 1 for unrelated ones."""
    dot = sum(x * y for x, y in zip(first, second, strict=True))
    lengths = math.sqrt(sum(x * x for x in first)) * math.sqrt(sum(y * y for y in second))
    return 1 - dot / lengths if lengths else 1.0


def _percentile(values: list[float], percentile: float) -> float:
    """The value below which `percentile` percent of the values fall (interpolated)."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
