"""Turn the user's question into better search queries before retrieval.

A transformation takes the list of queries so far and returns a new one. Only
retrieval uses these queries: reranking and the answer always use the original
question. The model sees the question only, never any document.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import Field

from app.rag.config import Settings

TRANSFORM_PROMPT_VERSION = "v1"

# Transformations must be requested in this order.
ORDER = ("rewrite", "multi_query", "hyde")


@dataclass(frozen=True)
class SearchQuery:
    """One thing to search for."""

    text: str
    origin: str = "original"  # or the name of the transformation that wrote it
    is_passage: bool = False  # a passage is embedded like a document, not a question


# Calls the language model: (system prompt, user text) -> answer.
Ask = Callable[[str, str], str]


class TransformParams(Settings):
    """Settings every transformation has."""

    model: str | None = Field(
        None, min_length=1, max_length=100, description="Default: the configured chat model"
    )


class RewriteParams(TransformParams):
    """Settings of the `rewrite` transformation."""

    max_output_tokens: int = Field(100, ge=16, le=300)
    include_original: bool = Field(False, description="Search for the original question too")


class MultiQueryParams(TransformParams):
    """Settings of the `multi_query` transformation."""

    max_output_tokens: int = Field(200, ge=32, le=500)
    variants: int = Field(3, ge=1, le=5, description="Number of extra phrasings")


class HydeParams(TransformParams):
    """Settings of the `hyde` transformation."""

    max_output_tokens: int = Field(200, ge=32, le=400)
    include_original: bool = Field(True, description="Search for the original question too")


REWRITE_PROMPT = """Rewrite the user's question so that a document search finds the answer.
Make it clear and specific, expand abbreviations you are sure of, and keep all names,
numbers and codes exactly. Do not answer it. Reply with the rewritten question only."""

MULTI_QUERY_PROMPT = """You write search queries. Given a question, write {count} different
search queries that ask the same thing in other words. Keep all names, numbers and codes
exactly. Do not answer. Reply with exactly {count} lines, one query per line, and nothing
else."""

HYDE_PROMPT = """Write a short passage, as it might appear in a company document, that
answers the user's question. Invented details are fine: the passage is only used to
search for real documents. Reply with the passage only."""

# A leading "1." "2)" "-" or "*" that a model puts before list items.
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")


def rewrite(queries: list[SearchQuery], params: RewriteParams, ask: Ask) -> list[SearchQuery]:
    """Add a clearer version of the first query, or replace it with that."""
    answer = ask(REWRITE_PROMPT, queries[0].text).strip().strip('"')
    if not answer:
        return queries
    new = SearchQuery(answer, "rewrite")
    return [queries[0], new, *queries[1:]] if params.include_original else [new, *queries[1:]]


def multi_query(
    queries: list[SearchQuery], params: MultiQueryParams, ask: Ask
) -> list[SearchQuery]:
    """Add several other phrasings of the first query."""
    answer = ask(MULTI_QUERY_PROMPT.format(count=params.variants), queries[0].text)
    lines = [_LIST_MARKER.sub("", line).strip().strip('"') for line in answer.splitlines()]
    variants = [line for line in lines if line][: params.variants]
    return queries + [SearchQuery(line, "multi_query") for line in variants]


def hyde(queries: list[SearchQuery], params: HydeParams, ask: Ask) -> list[SearchQuery]:
    """Search with a made-up answer passage (Hypothetical Document Embeddings)."""
    passage = ask(HYDE_PROMPT, queries[0].text).strip()
    if not passage:
        return queries
    kept = queries if params.include_original else queries[1:]
    return [*kept, SearchQuery(passage, "hyde", is_passage=True)]


def without_duplicates(queries: list[SearchQuery]) -> list[SearchQuery]:
    """Drop queries whose text was already asked, ignoring case."""
    unique: dict[str, SearchQuery] = {}
    for query in queries:
        unique.setdefault(query.text.casefold(), query)
    return list(unique.values())
