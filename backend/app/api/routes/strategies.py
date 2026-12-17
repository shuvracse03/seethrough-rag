"""The catalogue of available strategies and their settings."""

from fastapi import APIRouter

from app.core.exceptions import NotFoundError
from app.ingestion.chunkers import registry as chunking
from app.rag import strategies as querying

router = APIRouter(prefix="/strategies", tags=["strategies"])


def _category(category: str) -> list[dict]:
    """Catalogue entries of one category."""
    if category == "chunking":
        return [chunking.describe(name) for name in chunking.STRATEGIES]
    if category in querying.CATEGORIES:
        return [querying.describe(category, name) for name in querying.CATEGORIES[category]]
    raise NotFoundError("Unknown strategy category")


@router.get("")
def list_strategies() -> dict:
    """All strategies, by category."""
    return {name: _category(name) for name in ("chunking", *querying.CATEGORIES)}


@router.get("/{category}")
def list_category(category: str) -> list[dict]:
    """Strategies of one category."""
    return _category(category)


@router.get("/{category}/{name}")
def get_strategy(category: str, name: str) -> dict:
    """One strategy's parameters, defaults and constraints."""
    for strategy in _category(category):
        if strategy["name"] == name:
            return strategy
    raise NotFoundError("Unknown strategy")
