"""Average the saved per-question metrics at whichever k is chosen."""

# Metric name in the API, and its column title.
RETRIEVAL_METRICS = {
    "precision": "Precision",
    "recall": "Recall",
    "hit_rate": "Hit rate",
    "mrr": "MRR",
    "map": "MAP",
    "ndcg": "NDCG",
}
LEVELS = {"passage": "Passages (chunk level)", "doc": "Documents"}


def levels_present(results: list[dict]) -> list[str]:
    """Which kinds of ground truth these questions have."""
    return [
        level
        for level in LEVELS
        if any(f"{level}_recall" in result["metrics_by_k"] for result in results)
    ]


def value_at(result: dict, level: str, metric: str, k: int) -> float | None:
    """One question's metric at k, or None if the question has no such ground truth."""
    values = result["metrics_by_k"].get(f"{level}_{metric}")
    return values[min(k, len(values)) - 1] if values else None


def mean_at(results: list[dict], level: str, metric: str, k: int) -> float | None:
    """The average over the questions that have this metric."""
    values = [value_at(result, level, metric, k) for result in results]
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None
