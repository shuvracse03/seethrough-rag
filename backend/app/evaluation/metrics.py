"""Metrics computed by plain code, with no model involved.

Ground truth is given as documents (filename or id) and as passages: snippets of
text that a good result must contain. Passages stay valid whatever the chunking,
which chunk ids would not. A passage cut in two by the chunker is not found.

Retrieval metrics look at the first K results:
- hit_rate:  1 if anything relevant was found
- recall:    share of the relevant items found
- precision: share of the K places holding something relevant
- mrr:       1 / position of the first relevant result
- map:       precision at each position that found something new, averaged
- ndcg:      like recall, but items found earlier count for more
"""

import math
import re
from dataclasses import dataclass

# A chunk shorter than this is not counted as relevant just for being inside a passage.
MIN_PART_LENGTH = 40

_CITATION = re.compile(r"\[\s*(?:sources?\s*)?\d+(?:\s*,\s*\d+)*\s*\]", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?!\[)|\n+")


@dataclass
class Result:
    """One retrieved chunk, as far as the metrics care."""

    document_keys: set[str]  # its document's id and filename
    text: str


def normalise(text: str) -> str:
    """Ignore case and differences in spacing when comparing text."""
    return " ".join(text.split()).casefold()


def passages_in(text: str, passages: list[str]) -> set[int]:
    """Which passages (by position) the text holds, wholly or as a sizeable part of one."""
    body = normalise(text)
    found = set()
    for index, passage in enumerate(passages):
        wanted = normalise(passage)
        if wanted in body or (len(body) >= MIN_PART_LENGTH and body in wanted):
            found.add(index)
    return found


def ranking_metrics(found: list[set], total: int, k: int) -> dict[str, float]:
    """Metrics of a ranked list.

    `found[i]` holds the relevant items present in result `i`, and `total` is how
    many relevant items exist. An item found twice is only rewarded once.
    """
    seen: set = set()
    hits, first, precision_sum, gain = 0, None, 0.0, 0.0
    new_results = 0
    for position, items in enumerate(found[:k], start=1):
        if not items:
            continue
        hits += 1
        first = first or position
        if items - seen:
            new_results += 1
            precision_sum += new_results / position
            gain += 1 / math.log2(position + 1)
            seen |= items

    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(total, k) + 1))
    return {
        "hit_rate": float(hits > 0),
        "recall": len(seen) / total,
        "precision": hits / k,
        "mrr": 1 / first if first else 0.0,
        "map": precision_sum / min(total, k),
        "ndcg": gain / ideal,
    }


def retrieval_metrics(
    results: list[Result], documents: list[str], passages: list[str], k: int
) -> dict[str, float]:
    """Document-level (`doc_`) and passage-level (`passage_`) metrics, where known."""
    metrics = {}
    if documents:
        # Several chunks of one document count as one result at document level.
        ranked_documents: list[set[str]] = []
        for result in results:
            if result.document_keys not in ranked_documents:
                ranked_documents.append(result.document_keys)
        found = [keys & set(documents) for keys in ranked_documents]
        scores = ranking_metrics(found, len(set(documents)), k)
        metrics.update({f"doc_{name}": value for name, value in scores.items()})
    if passages:
        found = [passages_in(result.text, passages) for result in results]
        scores = ranking_metrics(found, len(passages), k)
        metrics.update({f"passage_{name}": value for name, value in scores.items()})
    return metrics


def metrics_at_every_k(
    results: list[Result], documents: list[str], passages: list[str], max_k: int
) -> dict[str, list[float]]:
    """The retrieval metrics for each cut-off from 1 to `max_k`.

    Each list holds the metric at k=1 first. Keeping them all means a reader can
    change k later without running the question again.
    """
    by_k: dict[str, list[float]] = {}
    for k in range(1, max_k + 1):
        for name, value in retrieval_metrics(results, documents, passages, k).items():
            by_k.setdefault(name, []).append(round(value, 4))
    return by_k


def context_recall(context_texts: list[str], passages: list[str]) -> float:
    """Share of the passages that reached the model, after expansion and compression."""
    found: set[int] = set()
    for text in context_texts:
        found |= passages_in(text, passages)
    return len(found) / len(passages)


def citation_coverage(answer: str) -> float:
    """Share of the answer's sentences that carry a citation."""
    sentences = [s for s in _SENTENCE_END.split(answer) if s.strip()]
    if not sentences:
        return 0.0
    return sum(bool(_CITATION.search(s)) for s in sentences) / len(sentences)


def citation_correctness(cited: list[Result], documents: list[str], passages: list[str]) -> float:
    """Share of cited sources that are relevant according to the ground truth."""
    if not cited:
        return 0.0
    correct = sum(
        bool(
            passages_in(source.text, passages)
            if passages
            else source.document_keys & set(documents)
        )
        for source in cited
    )
    return correct / len(cited)
