"""Validate a query's settings before any work is done, filling in every default."""

from dataclasses import dataclass

from app.core.config import get_settings
from app.core.exceptions import InvalidConfigError
from app.rag import strategies, transformations
from app.rag.config import QuerySettings, Settings
from app.rag.reranking.rerank import CrossEncoderParams


@dataclass
class Step:
    """A chosen strategy with its parameters."""

    strategy: strategies.Strategy
    params: Settings

    def config(self) -> dict:
        """The form in which the choice is saved with the run."""
        return {"strategy": self.strategy.name, "parameters": self.params.model_dump()}


@dataclass
class QueryPlan:
    """The strategies one query will use."""

    transformations: list[Step]  # enabled ones only, in the order they run
    retrieval: Step
    reranking: Step

    @property
    def reranks(self) -> bool:
        """True if a reranker re-orders the results."""
        return isinstance(self.reranking.params, CrossEncoderParams)

    def config(self) -> dict:
        """All choices with every parameter filled in."""
        return {
            "query_transformations": [step.config() for step in self.transformations],
            "retrieval": self.retrieval.config(),
            "reranking": self.reranking.config(),
        }


def plan_query(settings: QuerySettings) -> QueryPlan:
    """Check the requested strategies and the combination of them."""
    settings.generation.model = settings.generation.model or get_settings().chat_model
    retrieval = Step(*strategies.resolve("retrieval", settings.retrieval))
    reranking = Step(*strategies.resolve("reranking", settings.reranking))
    if isinstance(reranking.params, CrossEncoderParams):
        allowed = get_settings().reranker_models
        reranking.params.model = reranking.params.model or allowed[0]
        if reranking.params.model not in allowed:
            raise InvalidConfigError("This reranker model is not enabled", available=allowed)
        if reranking.params.candidate_k < retrieval.params.top_k:
            raise InvalidConfigError("Reranking candidate_k must be at least retrieval top_k")
    return QueryPlan(_plan_transformations(settings), retrieval, reranking)


def _plan_transformations(settings: QuerySettings) -> list[Step]:
    """Validate every listed transformation and keep the enabled ones."""
    steps, names = [], []
    for choice in settings.query_transformations:
        step = Step(*strategies.resolve("query-transformations", choice))
        step.params.model = step.params.model or get_settings().chat_model
        names.append(step.strategy.name)
        if choice.enabled:
            steps.append(step)
    expected = [name for name in transformations.ORDER if name in names]
    if names != expected:
        raise InvalidConfigError(
            "List each transformation once, in this order", order=list(transformations.ORDER)
        )
    return steps
