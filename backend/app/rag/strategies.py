"""The catalogue of query-time strategies: transformations, retrieval and reranking.

Each strategy is a name, a parameter model and usually a function. To add
one, write it and list it here; the API and validation pick it up from this file.
"""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import ValidationError

from app.core.config import get_settings
from app.core.exceptions import InvalidConfigError, NotFoundError
from app.rag.config import Settings, StrategyChoice
from app.rag.reranking.rerank import CrossEncoderParams, NoRerankingParams
from app.rag.retrieval.base import Candidate, SearchRequest
from app.rag.retrieval.bm25 import Bm25Params, retrieve_bm25
from app.rag.retrieval.dense import DenseParams, retrieve_dense
from app.rag.retrieval.hybrid import HybridParams, retrieve_hybrid
from app.rag.retrieval.mmr import MmrParams, retrieve_mmr
from app.rag.transformations import (
    HydeParams,
    MultiQueryParams,
    RewriteParams,
    hyde,
    multi_query,
    rewrite,
)


@dataclass(frozen=True)
class Strategy:
    """One entry of the catalogue."""

    name: str
    description: str
    params: type[Settings]
    constraints: tuple[str, ...] = ()
    # Retrieval strategies only:
    retrieve: Callable[[SearchRequest, Settings], tuple[list[Candidate], dict]] | None = None
    uses_embeddings: bool = False
    # Query transformations only:
    transform: Callable | None = None


def _by_name(*strategies: Strategy) -> dict[str, Strategy]:
    """Index strategies by their name."""
    return {strategy.name: strategy for strategy in strategies}


TRANSFORMATIONS = _by_name(
    Strategy("rewrite", "Rephrases the question for searching.", RewriteParams, transform=rewrite),
    Strategy(
        "multi_query",
        "Searches several phrasings and merges the results.",
        MultiQueryParams,
        transform=multi_query,
    ),
    Strategy(
        "hyde",
        "Writes a made-up answer and searches for text like it.",
        HydeParams,
        transform=hyde,
    ),
)

RETRIEVAL = _by_name(
    Strategy(
        "dense",
        "Embedding similarity: finds text with a similar meaning.",
        DenseParams,
        retrieve=retrieve_dense,
        uses_embeddings=True,
    ),
    Strategy(
        "bm25",
        "Word matching: good for names, codes and exact terms.",
        Bm25Params,
        retrieve=retrieve_bm25,
    ),
    Strategy(
        "hybrid",
        "Dense and BM25 results merged with Reciprocal Rank Fusion.",
        HybridParams,
        ("dense_weight and bm25_weight cannot both be 0",),
        retrieve=retrieve_hybrid,
        uses_embeddings=True,
    ),
    Strategy(
        "mmr",
        "Similar chunks, chosen so that they do not repeat each other.",
        MmrParams,
        ("candidate_k >= top_k",),
        retrieve=retrieve_mmr,
        uses_embeddings=True,
    ),
)

RERANKING = _by_name(
    Strategy("none", "Keep the order that retrieval produced.", NoRerankingParams),
    Strategy(
        "cross_encoder",
        "A small model reads question and chunk together and re-orders the results.",
        CrossEncoderParams,
        ("candidate_k >= retrieval top_k",),
    ),
)

CATEGORIES = {
    "query-transformations": TRANSFORMATIONS,
    "retrieval": RETRIEVAL,
    "reranking": RERANKING,
}
DEFAULTS = {"retrieval": "dense", "reranking": "none"}  # transformations are all optional


def resolve(category: str, choice: StrategyChoice) -> tuple[Strategy, Settings]:
    """Validate a requested strategy and fill in every parameter."""
    strategies = CATEGORIES[category]
    name = choice.strategy or DEFAULTS.get(category)
    if name not in strategies:
        raise InvalidConfigError(
            f"Unknown {category} strategy '{name}'", available=sorted(strategies)
        )
    try:
        params = strategies[name].params.model_validate(choice.parameters)
    except ValidationError as exc:
        errors = [
            {"parameter": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()
        ]
        raise InvalidConfigError(f"Invalid {category} parameters", errors=errors) from exc
    return strategies[name], params


def describe(category: str, name: str) -> dict:
    """Catalogue entry of one strategy, for the strategies API."""
    if name not in CATEGORIES[category]:
        raise NotFoundError("Unknown strategy")
    strategy = CATEGORIES[category][name]
    entry = {
        "name": name,
        "category": category,
        "description": strategy.description,
        "default": name == DEFAULTS.get(category),
        "applies_at": "query",
        "defaults": strategy.params().model_dump(),
        "parameter_schema": strategy.params.model_json_schema(),
        "constraints": list(strategy.constraints),
    }
    if strategy.params is CrossEncoderParams:
        entry["allowed_models"] = get_settings().reranker_models  # the first is the default
    return entry
