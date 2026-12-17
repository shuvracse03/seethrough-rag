"""Widen a retrieved chunk to the text around it, before the model reads it."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import CHUNK_ROLE, Chunk
from app.rag.context_builder import Evidence


def evidence_options(
    db: Session, chunk: Chunk, expand_parent: bool, adjacent_chunks: int
) -> list[Evidence]:
    """What could represent a chunk in the context, the widest first.

    The last option is always the chunk alone, used if the wider ones do not fit.
    """
    anchor = chunk
    if expand_parent and chunk.parent_chunk_id:
        anchor = db.get(Chunk, chunk.parent_chunk_id) or chunk

    options = []
    if adjacent_chunks:
        before = _neighbours(db, anchor, adjacent_chunks, forward=False)
        after = _neighbours(db, anchor, adjacent_chunks, forward=True)
        options.append(Evidence(anchor, [*before, anchor, *after]))
    if anchor is not chunk or adjacent_chunks:
        options.append(Evidence(anchor, [anchor]))
    options.append(Evidence(chunk, [chunk]))
    return options


def _neighbours(db: Session, chunk: Chunk, count: int, forward: bool) -> list[Chunk]:
    """Up to `count` chunks of the same kind before or after, in reading order."""
    position = Chunk.chunk_index
    query = (
        select(Chunk)
        .where(
            Chunk.index_build_id == chunk.index_build_id,
            Chunk.document_id == chunk.document_id,
            CHUNK_ROLE == chunk.meta.get("role", "chunk"),
            position > chunk.chunk_index if forward else position < chunk.chunk_index,
        )
        .order_by(position if forward else position.desc())
        .limit(count)
    )
    found = list(db.scalars(query))
    return found if forward else found[::-1]


def join_chunks(chunks: list[Chunk]) -> str:
    """The chunks as one text, without repeating where neighbours overlap."""
    parts: list[str] = []
    covered_to = None  # end position, in the document's text, of what is already included
    for chunk in chunks:
        start, end = chunk.meta.get("start_char"), chunk.meta.get("end_char")
        text = chunk.content
        # Positions only map onto the content if the chunk is an unchanged slice.
        is_slice = start is not None and end is not None and end - start == len(text)
        if covered_to is not None and is_slice and start < covered_to:
            text = text[covered_to - start :]
        if text.strip():
            parts.append(text.strip())
        covered_to = end
    return "\n".join(parts)
