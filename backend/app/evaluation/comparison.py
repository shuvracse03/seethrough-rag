"""Put evaluations of the same questions side by side, and export them."""

import csv
import io

# A drop smaller than this against the baseline is not reported as a regression.
REGRESSION_MARGIN = 0.01


def compare(variants: list[dict]) -> dict:
    """Compare evaluations; the first one is the baseline.

    Each variant holds `label`, `evaluation_id`, `summary`, `config` and `results`
    (one dict per question, with `item_id`, `question`, `metrics`, `answer`...).
    """
    baseline = variants[0]["label"]
    questions: dict = {}
    for variant in variants:
        for result in variant["results"]:
            entry = questions.setdefault(
                result["item_id"],
                {"item_id": result["item_id"], "question": result["question"], "variants": {}},
            )
            entry["variants"][variant["label"]] = {
                key: result[key]
                for key in ("metrics", "answer", "abstained", "failures", "error", "run_id")
            }

    for entry in questions.values():
        base = entry["variants"].get(baseline, {}).get("metrics", {})
        entry["regressions"] = [
            {"label": label, "metric": name, "baseline": base[name], "value": value}
            for label, outcome in entry["variants"].items()
            if label != baseline
            for name, value in outcome["metrics"].items()
            if name in base and value < base[name] - REGRESSION_MARGIN
        ]
    return {
        "baseline": baseline,
        "variants": [
            {key: v[key] for key in ("label", "evaluation_id", "config", "summary")}
            for v in variants
        ],
        "questions": list(questions.values()),
    }


def to_csv(comparison: dict) -> str:
    """One row per question and variant."""
    metric_names = sorted(
        {
            name
            for question in comparison["questions"]
            for outcome in question["variants"].values()
            for name in outcome["metrics"]
        }
    )
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["question", "variant", "answer", "failures", "error", *metric_names])
    for question in comparison["questions"]:
        for label, outcome in question["variants"].items():
            writer.writerow(
                [
                    _safe_cell(question["question"]),
                    _safe_cell(label),
                    _safe_cell(outcome["answer"] or ""),
                    "; ".join(outcome["failures"]),
                    _safe_cell(outcome["error"] or ""),
                    *[outcome["metrics"].get(name, "") for name in metric_names],
                ]
            )
    return output.getvalue()


def _safe_cell(text: str) -> str:
    """Stop spreadsheets from running a cell as a formula."""
    return f"'{text}" if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text
