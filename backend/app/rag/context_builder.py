"""Choose what the model gets to read, within a token budget."""

from collections.abc import Callable
from dataclasses import dataclass, field

from app.db.models import Chunk
from app.ingestion import tokenizer
from app.rag.retrieval.base import Candidate

# Why a retrieved chunk was left out of the context.
DUPLICATE = "duplicate"
OVER_BUDGET = "over token budget"


@dataclass
class Evidence:
    """One way of showing a retrieved chunk to the model."""

    anchor: Chunk  # the chunk itself, or its parent
    chunks: list[Chunk]  # the anchor, possibly with its neighbours


@dataclass
class Source:
    """One numbered piece of evidence shown to the model."""

    number: int  # the [n] the model uses to cite it
    candidate: Candidate
    document_name: str
    text: str
    token_count: int
    chunks: list[Chunk]  # every chunk the text was made from


@dataclass
class Context:
    """What goes to the model, and what was left out and why."""

    sources: list[Source] = field(default_factory=list)
    excluded: dict[int, str] = field(default_factory=dict)  # candidate rank -> reason
    token_count: int = 0


def build_context(
    candidates: list[Candidate],
    document_names: dict,
    max_context_tokens: int,
    options: Callable[[Chunk], list[Evidence]],
    render: Callable[[list[Chunk]], str],
) -> Context:
    """Take candidates in rank order until the budget is used up.

    `options` lists the ways to show a chunk, widest first, and `render` turns
    chunks into text. The widest option that fits is used. A candidate that does
    not fit is skipped, so a smaller one further down may still be included. No
    chunk is shown twice.
    """
    context = Context()
    shown_ids: set = set()
    shown_texts: set[str] = set()
    for candidate in candidates:
        name = document_names[candidate.chunk.document_id]
        reason = OVER_BUDGET
        for evidence in options(candidate.chunk):
            anchor = evidence.anchor
            if anchor.id in shown_ids or anchor.content_hash in shown_texts:
                reason = DUPLICATE
                break
            chunks = [chunk for chunk in evidence.chunks if chunk.id not in shown_ids]
            text = render(chunks)
            tokens = tokenizer.count_tokens(f"{name}\n{text}")
            if context.token_count + tokens > max_context_tokens:
                continue

            number = len(context.sources) + 1
            context.sources.append(Source(number, candidate, name, text, tokens, chunks))
            context.token_count += tokens
            shown_ids.update(chunk.id for chunk in chunks)
            shown_texts.add(anchor.content_hash)
            reason = None
            break
        if reason:
            context.excluded[candidate.rank] = reason
    return context
