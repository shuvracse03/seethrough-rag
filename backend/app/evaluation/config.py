"""Settings of an evaluation. They are saved with every evaluation."""

from pydantic import Field

from app.rag.config import Settings

# The deepest cut-off that retrieval metrics are computed for.
MAX_K = 50


class JudgeConfig(Settings):
    """A language model that grades answers. Slow on a CPU, so it is off by default."""

    enabled: bool = False
    model: str | None = Field(
        None, min_length=1, max_length=100, description="Default: the configured chat model"
    )


class EvaluationConfig(Settings):
    """What is measured, and how."""

    k: int = Field(5, ge=1, le=MAX_K, description="Cut-off of the retrieval metrics")
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    # Optional prices, to estimate what a hosted model would cost. Local models are free.
    price_per_million_input_tokens: float = Field(0, ge=0)
    price_per_million_output_tokens: float = Field(0, ge=0)
