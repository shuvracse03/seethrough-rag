"""Recursive chunking: cut at paragraphs first, then lines, sentences and words."""

from pydantic import Field, model_validator

from app.ingestion.chunkers.base import (
    MAX_EMBED_TOKENS,
    Chunk,
    ChunkContext,
    ChunkParams,
    SourceText,
)

# Tried in this order: paragraph, line, sentence, word.
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " "]


class RecursiveParams(ChunkParams):
    """Settings of the `recursive` strategy (the default strategy)."""

    chunk_size: int = Field(512, ge=16, le=MAX_EMBED_TOKENS, description="Maximum tokens")
    chunk_overlap: int = Field(64, ge=0, description="Tokens repeated from the previous chunk")
    separators: list[str] = Field(
        default=DEFAULT_SEPARATORS,
        max_length=20,
        description="Tried in order; a piece that is still too large is cut between tokens",
    )

    @model_validator(mode="after")
    def check(self) -> "RecursiveParams":
        """Reject settings that contradict each other."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if any(separator == "" for separator in self.separators):
            raise ValueError("separators cannot contain an empty string")
        return self


def chunk_recursive(
    source: SourceText, params: RecursiveParams, context: ChunkContext
) -> list[Chunk]:
    """Chunk the whole document recursively."""
    spans = recursive_spans(
        source, 0, len(source.text), params.chunk_size, params.chunk_overlap, params.separators
    )
    return [chunk for start, end in spans if (chunk := source.chunk(start, end))]


def recursive_spans(
    source: SourceText,
    start: int,
    end: int,
    size: int,
    overlap: int,
    separators: list[str],
) -> list[tuple[int, int]]:
    """Cut one span into overlapping pieces of at most `size` tokens.

    Other strategies use this too.
    """
    # New text per piece is capped at size - overlap, so adding the overlap stays within size.
    new_text_limit = size - overlap

    # Step 1: cut into small pieces, then glue neighbours back while they fit.
    merged: list[tuple[int, int]] = []
    for left, right in _split(source, start, end, separators, new_text_limit):
        if merged:
            # The first piece gets no overlap, so it may use the full size.
            budget = size if len(merged) == 1 else new_text_limit
            if source.count_tokens_between(merged[-1][0], right) <= budget:
                merged[-1] = (merged[-1][0], right)
                continue
        merged.append((left, right))

    # Step 2: start every piece after the first a little earlier, to overlap.
    spans: list[tuple[int, int]] = []
    for index, (left, right) in enumerate(merged):
        if index:
            left = source.step_back(left, overlap, after=spans[-1][0])
        spans.append((left, right))
    return spans


def _split(
    source: SourceText, start: int, end: int, separators: list[str], limit: int
) -> list[tuple[int, int]]:
    """Cut a span into back-to-back pieces of at most `limit` tokens.

    Uses the first separator that occurs; pieces still too large are cut again
    with the remaining separators, and finally between tokens.
    """
    if source.count_tokens_between(start, end) <= limit:
        return [(start, end)]

    for index, separator in enumerate(separators):
        cuts = _positions_after(source.text, separator, start, end)
        if not cuts:
            continue
        pieces = []
        for left, right in zip([start, *cuts], [*cuts, end], strict=True):
            pieces += _split(source, left, right, separators[index + 1 :], limit)
        return pieces

    windows = source.token_windows(start, end, limit, 0)
    lefts = [start, *(left for left, _ in windows[1:])]
    return list(zip(lefts, [*lefts[1:], end], strict=True))


def _positions_after(text: str, separator: str, start: int, end: int) -> list[int]:
    """Positions just after each `separator` inside the span (not at its very end)."""
    positions = []
    found = text.find(separator, start, end)
    while found != -1 and found + len(separator) < end:
        positions.append(found + len(separator))
        found = text.find(separator, found + len(separator), end)
    return positions
