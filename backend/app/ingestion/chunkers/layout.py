"""Layout-aware chunking: follow the document's sections, paragraphs and tables."""

from pydantic import Field, model_validator

from app.ingestion import tokenizer
from app.ingestion.chunkers.base import (
    MAX_EMBED_TOKENS,
    Chunk,
    ChunkContext,
    ChunkParams,
    SourceText,
)
from app.ingestion.chunkers.recursive import DEFAULT_SEPARATORS, recursive_spans
from app.ingestion.chunkers.sections import sections

# Below this many tokens of room there is no point in reserving space for a heading
# or in repeating a table header.
MIN_USEFUL_ROOM = 8


class LayoutParams(ChunkParams):
    """Settings of the `layout` strategy."""

    max_chunk_size: int = Field(512, ge=16, le=MAX_EMBED_TOKENS, description="Maximum tokens")
    chunk_overlap: int = Field(0, ge=0, description="Only between pieces of one split block")
    respect_headings: bool = Field(True, description="Never merge across sections")
    keep_tables_whole: bool = Field(
        True, description=f"Split a table only above {MAX_EMBED_TOKENS} tokens"
    )
    repeat_table_header: bool = True
    merge_small_blocks: bool = True

    @model_validator(mode="after")
    def check(self) -> "LayoutParams":
        """Reject settings that contradict each other."""
        if self.chunk_overlap >= self.max_chunk_size:
            raise ValueError("chunk_overlap must be smaller than max_chunk_size")
        return self


def chunk_layout(source: SourceText, params: LayoutParams, context: ChunkContext) -> list[Chunk]:
    """Chunk section by section, merging small blocks and splitting large ones."""
    builder = _SectionBuilder(source, params)
    for section in sections(source, params.respect_headings):
        for block_index in section:
            builder.add(block_index)
        builder.flush()  # chunks never cross a section
    return builder.chunks


class _SectionBuilder:
    """Collects blocks one at a time and emits chunks when they are full."""

    def __init__(self, source: SourceText, params: LayoutParams) -> None:
        """Start with no chunks and nothing waiting."""
        self.source = source
        self.params = params
        self.chunks: list[Chunk] = []
        self.pending: list[int] = []  # blocks waiting to become one chunk

    def flush(self) -> None:
        """Turn the waiting blocks into one chunk."""
        if self.pending:
            start, end = self.source.block_span(self.pending[0], self.pending[-1])
            if chunk := self.source.chunk(start, end):
                self.chunks.append(chunk)
        self.pending.clear()

    def add(self, block_index: int) -> None:
        """Place one block: merge it with the waiting ones, or split it if too large."""
        start, end = self.source.block_span(block_index, block_index)
        tokens = self.source.count_tokens_between(start, end)
        is_table = self.source.blocks[block_index].type == "table"

        # A table that is kept whole may grow up to the model's limit.
        if is_table and self.params.keep_tables_whole:
            limit = MAX_EMBED_TOKENS
        else:
            limit = self.params.max_chunk_size

        if tokens <= limit:
            self._add_fitting_block(block_index, end, tokens, is_table, limit)
        elif is_table:
            self._add_split_table(block_index)
        else:
            self._add_split_text(start, end)

    def _only_headings_pending(self) -> bool:
        """True if nothing but headings is waiting (also true if nothing waits)."""
        return all(self.source.blocks[i].type == "heading" for i in self.pending)

    def _add_fitting_block(
        self, block_index: int, end: int, tokens: int, is_table: bool, limit: int
    ) -> None:
        """Queue a block that is small enough to stay in one piece."""
        max_size = self.params.max_chunk_size
        # A large whole table takes a heading along, but no ordinary text.
        is_large_table = is_table and tokens > max_size

        if self.pending:
            merged_start = self.source.block_starts[self.pending[0]]
            merged_size = self.source.count_tokens_between(merged_start, end)
            only_headings = self._only_headings_pending()
            fits = merged_size <= max(max_size, limit)
            # A heading is always joined with its text, even if merging is off.
            may_merge = self.params.merge_small_blocks or only_headings
            table_after_text = is_large_table and not only_headings
            if not fits or not may_merge or table_after_text:
                self.flush()

        self.pending.append(block_index)
        if is_large_table:
            self.flush()

    def _add_split_text(self, start: int, end: int) -> None:
        """Split an oversized paragraph; a waiting heading joins its first piece."""
        if self.pending and self._only_headings_pending():
            start = self.source.block_starts[self.pending[0]]
            self.pending.clear()
        self.flush()
        pieces = recursive_spans(
            self.source,
            start,
            end,
            self.params.max_chunk_size,
            self.params.chunk_overlap,
            DEFAULT_SEPARATORS,
        )
        for piece_start, piece_end in pieces:
            if chunk := self.source.chunk(piece_start, piece_end):
                self.chunks.append(chunk)

    def _add_split_table(self, block_index: int) -> None:
        """Split an oversized table; a waiting heading goes in front of its first piece."""
        table_start, _ = self.source.block_span(block_index, block_index)
        heading_start = None
        heading_text = ""  # includes the separator between heading and table
        if self.pending and self._only_headings_pending():
            heading_start = self.source.block_starts[self.pending[0]]
            heading_text = self.source.text[heading_start:table_start]
            self.pending.clear()
        self.flush()

        pieces = _split_table(self.source, block_index, self.params, heading_text.strip())
        if heading_start is not None:
            first = pieces[0]
            first.set_content(f"{heading_text}{first.content}")
            first.start_char = heading_start
            first.block_start -= heading_text.count("\n\n")
        self.chunks.extend(pieces)


def _split_table(
    source: SourceText, block_index: int, params: LayoutParams, heading_text: str
) -> list[Chunk]:
    """Split a table between rows, optionally repeating its header in every piece.

    `heading_text` will be put in front of the first piece, so room is left for it.
    """
    start, end = source.block_span(block_index, block_index)

    # Character positions of each line of the table.
    lines, position = [], start
    for line in source.blocks[block_index].text.splitlines(keepends=True):
        lines.append((position, position + len(line)))
        position += len(line)

    # A Markdown table is a header row, a |---| rule, then the data rows.
    has_header = len(lines) > 2 and set(source.text[slice(*lines[1])].strip()) <= set("|-: ")
    header_end = lines[1][1] if has_header else start
    header = source.text[start:header_end].strip()
    repeat_header = params.repeat_table_header and has_header

    room = params.max_chunk_size - tokenizer.count_tokens(heading_text)
    if room < MIN_USEFUL_ROOM:
        room = params.max_chunk_size
    row_budget = room
    if repeat_header:
        row_budget = room - source.count_tokens_between(start, header_end)
        if row_budget < MIN_USEFUL_ROOM:  # the header nearly fills a chunk by itself
            repeat_header, row_budget = False, room

    rows = lines[2:] if repeat_header else lines
    chunks: list[Chunk] = []
    for group_start, group_end, warnings in _group_rows(source, rows, row_budget):
        chunk = source.chunk(group_start, group_end, warnings)
        if chunk is None:
            continue
        if repeat_header:
            chunk.set_content(f"{header}\n{chunk.content}")
            chunk.extra = {"derived": True}  # content no longer equals the source span
            if not chunks:  # the first piece's source reference includes the header
                chunk.start_char = start
        chunks.append(chunk)

    if not chunks and (whole := source.chunk(start, end)):
        chunks = [whole]
    return chunks


def _group_rows(
    source: SourceText, rows: list[tuple[int, int]], budget: int
) -> list[tuple[int, int, list[str]]]:
    """Pack table rows into groups of at most `budget` tokens: (start, end, warnings)."""
    groups: list[tuple[int, int, list[str]]] = []
    for row_start, row_end in rows:
        if source.count_tokens_between(row_start, row_end) > budget:
            note = "A table row exceeded max_chunk_size and was split"
            for start, end in source.token_windows(row_start, row_end, budget, 0):
                groups.append((start, end, [note]))
            continue

        previous = groups[-1] if groups else None
        can_extend = (
            previous is not None
            and not previous[2]  # never extend a piece of a split row
            and source.count_tokens_between(previous[0], row_end) <= budget
        )
        if can_extend:
            groups[-1] = (previous[0], row_end, [])
        else:
            groups.append((row_start, row_end, []))
    return groups
