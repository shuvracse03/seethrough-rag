"""Shared building blocks for every chunking strategy.

How chunking works here: all blocks of a parsed document are joined into one long
string. A strategy only decides *where to cut* that string, as (start, end)
character positions. `SourceText.chunk()` then turns a position pair into a
`Chunk` with its pages and headings, so every chunk can be traced to its source.

Sizes are measured in tokens of the embedding model.
"""

import bisect
from dataclasses import dataclass, field, replace

from pydantic import BaseModel, ConfigDict

from app.ingestion import tokenizer
from app.ingestion.embeddings.base import EmbeddingModel
from app.ingestion.models import Block, ParsedDocument
from app.providers.llm.base import ChatModel

# nomic-embed-text accepts 2048 tokens; this leaves room for the task prefix and headers.
MAX_EMBED_TOKENS = 1800

# What is put between two blocks when they are joined.
BLOCK_SEPARATOR = "\n\n"


class ChunkParams(BaseModel):
    """Base class for a strategy's settings. Unknown settings are rejected."""

    model_config = ConfigDict(extra="forbid")


@dataclass
class ChunkContext:
    """Things a strategy may need besides the document itself."""

    filename: str = "document"
    embedder: EmbeddingModel | None = None  # used by semantic chunking
    llm: ChatModel | None = None  # used by proposition chunking


@dataclass
class Chunk:
    """One piece of a document, produced by a strategy and not yet saved."""

    content: str
    token_count: int
    # Where the chunk comes from.
    start_char: int
    end_char: int
    pages: list[int]
    headings: list[str]  # section path, outermost first
    block_start: int  # index of the first block it covers
    block_end: int  # index of the last block it covers
    block_types: list[str]

    warnings: list[str] = field(default_factory=list)
    # "chunk" (normal), "parent" (stored for context, never searched) or "child".
    role: str = "chunk"
    parent: int | None = None  # for a child: position of its parent in the chunk list
    context_prefix: str = ""  # header embedded in front of the content, stored separately
    extra: dict = field(default_factory=dict)  # strategy-specific metadata

    @property
    def embed_text(self) -> str:
        """The text that is actually embedded: the header (if any) and the content."""
        if self.context_prefix:
            return f"{self.context_prefix}\n{self.content}"
        return self.content

    def set_content(self, content: str) -> None:
        """Replace the content and keep the token count in step."""
        self.content = content
        self.token_count = tokenizer.count_tokens(content)

    def derive(self, content: str, warnings: list[str]) -> "Chunk":
        """A rewritten version of this chunk that keeps its source references."""
        return replace(
            self,
            content=content,
            token_count=tokenizer.count_tokens(content),
            warnings=list(warnings),
            extra={**self.extra, "derived": True},
        )


class SourceText:
    """A whole document as one string, with helpers to measure and cut it.

    Positions are character offsets into `self.text`. A token starting with "##"
    is the continuation of a word, and cuts avoid landing there.
    """

    def __init__(self, document: ParsedDocument) -> None:
        """Join the blocks, remember where each starts, and tokenize the result."""
        self.blocks: list[Block] = document.blocks
        self.page_is_unit = document.page_is_unit
        self.title = document.title

        # Character position at which each block starts.
        self.block_starts: list[int] = []
        position = 0
        for block in self.blocks:
            self.block_starts.append(position)
            position += len(block.text) + len(BLOCK_SEPARATOR)
        self.text = BLOCK_SEPARATOR.join(block.text for block in self.blocks)

        self.tokens, self.token_offsets = tokenizer.encode(self.text)
        self._token_starts = [start for start, _ in self.token_offsets]

    # -- Blocks --

    def block_index(self, position: int) -> int:
        """Index of the block that contains this character position."""
        return max(bisect.bisect_right(self.block_starts, position) - 1, 0)

    def block_at(self, position: int) -> Block:
        """The block that contains this character position."""
        return self.blocks[self.block_index(position)]

    def block_span(self, first_block: int, last_block: int) -> tuple[int, int]:
        """Character positions covering the blocks from `first_block` to `last_block`."""
        end = self.block_starts[last_block] + len(self.blocks[last_block].text)
        return self.block_starts[first_block], end

    # -- Tokens --

    def token_range(self, start: int, end: int) -> tuple[int, int]:
        """Token indexes [first, last) of the tokens that begin between two positions."""
        first = bisect.bisect_left(self._token_starts, start)
        last = bisect.bisect_left(self._token_starts, end)
        return first, last

    def count_tokens_between(self, start: int, end: int) -> int:
        """Size in tokens of the text between two positions."""
        first, last = self.token_range(start, end)
        return last - first

    def _previous_word_start(self, index: int, lowest: int) -> int:
        """Move a token index back to the start of its word, staying above `lowest`.

        If one word fills the whole range, it has to be cut, so `index` is returned.
        """
        candidate = index
        while candidate > lowest and self.tokens[candidate].startswith("##"):
            candidate -= 1
        return candidate if candidate > lowest else index

    def _next_word_start(self, index: int, highest: int) -> int:
        """Move a token index forward to the next word start, at most to `highest`."""
        while index < highest and self.tokens[index].startswith("##"):
            index += 1
        return index

    def token_windows(self, start: int, end: int, size: int, overlap: int) -> list[tuple[int, int]]:
        """Cut a span into pieces of at most `size` tokens that share about `overlap`."""
        first, last = self.token_range(start, end)
        spans = []
        position = first
        while position < last:
            stop = min(position + size, last)
            if stop < last:
                stop = self._previous_word_start(stop, position)
            spans.append((self.token_offsets[position][0], self.token_offsets[stop - 1][1]))
            if stop >= last:
                break
            # The next window starts `overlap` tokens back, but always moves forward.
            position = self._next_word_start(max(stop - overlap, position + 1), stop)
        return spans

    def step_back(self, start: int, tokens: int, after: int) -> int:
        """Move `start` back by at most `tokens` tokens, but stay later than `after`.

        Used to add overlap with the previous chunk.
        """
        if tokens <= 0:
            return start
        first = bisect.bisect_left(self._token_starts, start)
        earliest = bisect.bisect_right(self._token_starts, after)
        index = self._next_word_start(max(first - tokens, earliest), first)
        return self.token_offsets[index][0] if index < first else start

    # -- Chunks --

    def chunk(self, start: int, end: int, warnings: list[str] | None = None) -> Chunk | None:
        """Make a chunk from two positions; None if there is only whitespace there."""
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        if start >= end:
            return None

        content = self.text[start:end]
        first_block = self.block_index(start)
        last_block = self.block_index(end - 1)
        covered = self.blocks[first_block : last_block + 1]
        # A chunk may open with stacked headings: use the section of the text below them.
        leading = next((block for block in covered if block.type != "heading"), covered[-1])
        return Chunk(
            content=content,
            token_count=tokenizer.count_tokens(content),
            start_char=start,
            end_char=end,
            pages=sorted({block.page for block in covered if block.page is not None}),
            headings=leading.headings,
            block_start=first_block,
            block_end=last_block,
            block_types=sorted({block.type for block in covered}),
            warnings=list(warnings or []),
        )


def enforce_limit(source: SourceText, chunks: list[Chunk]) -> list[Chunk]:
    """Safety net: cut any searchable chunk that is too big for the embedding model."""
    result: list[Chunk] = []
    new_position: dict[int, int] = {}  # old list position -> new one, to fix parent links
    for old_position, chunk in enumerate(chunks):
        new_position[old_position] = len(result)
        if chunk.parent is not None:
            chunk.parent = new_position[chunk.parent]

        # Parents are never embedded, so they may be large.
        if chunk.role == "parent" or chunk.token_count <= MAX_EMBED_TOKENS:
            result.append(chunk)
        else:
            result.extend(_cut_oversized(source, chunk))
    return result


def _cut_oversized(source: SourceText, chunk: Chunk) -> list[Chunk]:
    """Cut one chunk into pieces of at most MAX_EMBED_TOKENS tokens."""
    note = f"Split further to stay under {MAX_EMBED_TOKENS} tokens"
    # Rewritten content (e.g. a repeated table header) no longer matches the source text.
    matches_source = chunk.content == source.text[chunk.start_char : chunk.end_char]
    _, offsets = tokenizer.encode(chunk.content)

    pieces = []
    for first in range(0, len(offsets), MAX_EMBED_TOKENS):
        last = min(first + MAX_EMBED_TOKENS, len(offsets)) - 1
        piece = replace(chunk, warnings=[*chunk.warnings, note])
        piece.set_content(chunk.content[offsets[first][0] : offsets[last][1]])
        if matches_source:
            piece.start_char = chunk.start_char + offsets[first][0]
            piece.end_char = chunk.start_char + offsets[last][1]
        pieces.append(piece)
    return pieces
