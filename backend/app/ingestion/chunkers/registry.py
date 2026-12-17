"""Strategy registry: each chunker is a name, a parameter model and a function."""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import ValidationError

from app.core.exceptions import InvalidConfigError, NotFoundError
from app.ingestion.chunkers.base import (
    MAX_EMBED_TOKENS,
    Chunk,
    ChunkContext,
    ChunkParams,
    SourceText,
    enforce_limit,
)
from app.ingestion.chunkers.contextual_header import ContextualHeaderParams, header_for
from app.ingestion.chunkers.fixed import FixedParams, chunk_fixed
from app.ingestion.chunkers.layout import LayoutParams, chunk_layout
from app.ingestion.chunkers.parent_child import ParentChildParams, chunk_parent_child
from app.ingestion.chunkers.proposition import PropositionParams, chunk_propositions
from app.ingestion.chunkers.recursive import RecursiveParams, chunk_recursive
from app.ingestion.chunkers.semantic import SemanticParams, chunk_semantic
from app.ingestion.chunkers.sentence import SentenceParams, chunk_sentences
from app.ingestion.models import ParsedDocument

DEFAULT_STRATEGY = "recursive"


def chunk_with_headers(
    source: SourceText, params: ContextualHeaderParams, context: ChunkContext
) -> list[Chunk]:
    """Run the base strategy, then give every embedded chunk a title and heading header."""
    base = STRATEGIES[params.base_strategy]
    chunks = base.run(source, base.params.model_validate(params.base_parameters), context)
    for chunk in chunks:
        chunk.context_prefix = header_for(source, chunk.headings, params.header_template, context)
    return chunks


@dataclass(frozen=True)
class Strategy:
    """A chunking strategy: its name, settings model and function."""

    name: str
    description: str
    params: type[ChunkParams]
    run: Callable[[SourceText, ChunkParams, ChunkContext], list[Chunk]]
    constraints: tuple[str, ...]


STRATEGIES = {
    s.name: s
    for s in (
        Strategy(
            "fixed",
            "Windows of equal size; the baseline.",
            FixedParams,
            chunk_fixed,
            (
                "chunk_overlap < chunk_size",
                f"chunk_size <= {MAX_EMBED_TOKENS} when unit is tokens",
            ),
        ),
        Strategy(
            "recursive",
            "Splits by paragraph, line, sentence and word until a piece fits.",
            RecursiveParams,
            chunk_recursive,
            ("chunk_overlap < chunk_size",),
        ),
        Strategy(
            "sentence",
            "Groups whole sentences.",
            SentenceParams,
            chunk_sentences,
            ("overlap_sentences < sentences_per_chunk",),
        ),
        Strategy(
            "layout",
            "Follows headings, sections, tables, slides and sheets.",
            LayoutParams,
            chunk_layout,
            ("chunk_overlap < max_chunk_size",),
        ),
        Strategy(
            "parent_child",
            "Small child chunks are searched; their parent holds the wider context.",
            ParentChildParams,
            chunk_parent_child,
            (
                "child_overlap < child_size",
                "parent_overlap < parent_size",
                "child_size < parent_size when parent_scope is section",
            ),
        ),
        Strategy(
            "semantic",
            "Splits where the meaning of neighbouring sentences changes.",
            SemanticParams,
            chunk_semantic,
            ("min_chunk_size < max_chunk_size", "chunk_overlap < max_chunk_size"),
        ),
        Strategy(
            "contextual_header",
            "A base strategy, with document title and heading path added for embedding.",
            ContextualHeaderParams,
            chunk_with_headers,
            ("base_parameters are validated by base_strategy",),
        ),
        Strategy(
            "proposition",
            "A language model rewrites passages as self-contained statements. Slow.",
            PropositionParams,
            chunk_propositions,
            ("passage_overlap < passage_size",),
        ),
    )
}


def resolve(strategy: str | None, parameters: dict | None) -> tuple[str, dict]:
    """Validate a request and return the strategy name with every parameter filled in."""
    name = strategy or DEFAULT_STRATEGY
    if name not in STRATEGIES:
        raise InvalidConfigError(
            f"Unknown chunking strategy '{name}'", available=sorted(STRATEGIES)
        )
    try:
        params = STRATEGIES[name].params.model_validate(parameters or {})
    except ValidationError as exc:
        errors = [
            {"parameter": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()
        ]
        raise InvalidConfigError("Invalid chunking parameters", errors=errors) from exc
    config = params.model_dump()
    if name == "contextual_header":
        _, config["base_parameters"] = resolve(params.base_strategy, params.base_parameters)
    return name, config


def describe(name: str) -> dict:
    """Catalogue entry of one strategy, for the strategies API."""
    if name not in STRATEGIES:
        raise NotFoundError("Unknown strategy")
    strategy = STRATEGIES[name]
    return {
        "name": name,
        "category": "chunking",
        "description": strategy.description,
        "default": name == DEFAULT_STRATEGY,
        "applies_at": "ingestion",
        "defaults": strategy.params().model_dump(),
        "parameter_schema": strategy.params.model_json_schema(),
        "constraints": list(strategy.constraints),
    }


def chunk_document(
    document: ParsedDocument, name: str, parameters: dict, context: ChunkContext | None = None
) -> list[Chunk]:
    """Run one strategy on a parsed document."""
    strategy = STRATEGIES[name]
    source = SourceText(document)
    params = strategy.params.model_validate(parameters)
    chunks = strategy.run(source, params, context or ChunkContext())
    return enforce_limit(source, chunks)
