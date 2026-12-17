"""Turn the per-question results of an evaluation into totals."""

import numpy as np

from app.evaluation.config import EvaluationConfig

# A percentile from a handful of samples says nothing, so each needs a minimum.
PERCENTILES = {50: 2, 95: 20, 99: 100}


def summarise(results: list[dict], config: EvaluationConfig) -> dict:
    """Averages of every metric, plus speed, tokens, cost and errors.

    Each result holds `metrics`, `error`, and for answered questions `latency_ms`,
    `input_tokens`, `output_tokens`, `candidates` and `stages`.
    """
    names = sorted({name for result in results for name in result["metrics"]})
    metrics = {}
    for name in names:
        values = [r["metrics"][name] for r in results if name in r["metrics"]]
        metrics[name] = {"mean": round(float(np.mean(values)), 4), "count": len(values)}

    answered = [r for r in results if not r["error"]]
    latencies = [r["latency_ms"] for r in answered]
    latency = {}
    if latencies:
        latency["mean"] = round(float(np.mean(latencies)))
        for percentile, minimum in PERCENTILES.items():
            if len(latencies) >= minimum:
                latency[f"p{percentile}"] = round(float(np.percentile(latencies, percentile)))

    stage_times: dict[str, list[int]] = {}
    for result in answered:
        totals: dict[str, int] = {}
        for stage in result["stages"]:
            totals[stage["name"]] = totals.get(stage["name"], 0) + stage["duration_ms"]
        for name, duration in totals.items():
            stage_times.setdefault(name, []).append(duration)

    input_tokens = sum(r["input_tokens"] or 0 for r in answered)
    output_tokens = sum(r["output_tokens"] or 0 for r in answered)
    cost = (
        input_tokens * config.price_per_million_input_tokens
        + output_tokens * config.price_per_million_output_tokens
    ) / 1_000_000
    return {
        "questions": len(results),
        "errors": len(results) - len(answered),
        "metrics": metrics,
        "latency_ms": latency,
        "stage_mean_ms": {n: round(float(np.mean(v))) for n, v in stage_times.items()},
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost": round(cost, 6),
        "mean_candidates": (
            round(float(np.mean([r["candidates"] for r in answered])), 2) if answered else 0
        ),
    }
