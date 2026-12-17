"""Settings a query may change. Every value used is saved with the query run."""

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Base class: unknown settings are rejected instead of silently ignored."""

    model_config = ConfigDict(extra="forbid")


class StrategyChoice(Settings):
    """A strategy by name, plus any parameters to override.

    Which parameters are allowed depends on the strategy; see app/rag/strategies.py.
    """

    strategy: str | None = None  # default: `dense` retrieval, `none` reranking
    parameters: dict = Field(default_factory=dict)


class TransformationChoice(StrategyChoice):
    """A query transformation. `enabled: false` switches it off without removing it."""

    strategy: str
    enabled: bool = True


class ContextSettings(Settings):
    """How retrieved chunks are turned into the text the model reads."""

    max_context_tokens: int = Field(2000, ge=100, le=6000)
    expand_parent: bool = Field(False, description="Show a child chunk's parent instead")
    adjacent_chunks: int = Field(0, ge=0, le=3, description="Neighbours to add on each side")
    compress: bool = Field(False, description="Keep only the sentences related to the question")
    compress_keep: float = Field(0.5, gt=0, le=1, description="Share of sentences to keep")


class GenerationSettings(Settings):
    """Which model answers, and how."""

    model: str | None = Field(
        None, min_length=1, max_length=100, description="Default: the configured chat model"
    )
    temperature: float = Field(0, ge=0, le=2)
    max_output_tokens: int = Field(500, ge=16, le=2000)


class QuerySettings(Settings):
    """All query-time settings."""

    query_transformations: list[TransformationChoice] = Field(default_factory=list)
    retrieval: StrategyChoice = Field(default_factory=StrategyChoice)
    reranking: StrategyChoice = Field(default_factory=StrategyChoice)
    context: ContextSettings = Field(default_factory=ContextSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
