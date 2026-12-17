"""The plain functions behind the screens."""

import run_trace
import scoring
from query_settings import DEFAULTS, from_api, to_api


def row(rank, before, source=None, reason=None):
    return {
        "rank": rank,
        "scores": {"retrieval_rank": before},
        "source_number": source,
        "excluded_reason": reason,
    }


TRACE = {
    "stages": [
        {"name": "retrieval", "duration_ms": 900, "details": {"retrieved": 2, "queries": [{}]}},
        {"name": "reranking", "duration_ms": 100, "details": {"scored": 2, "kept": 1}},
        {"name": "context", "duration_ms": 1, "details": {"tokens": 40}},
        {"name": "generation", "duration_ms": 2000, "details": {}},
    ],
    "retrieval": [row(2, 1, reason="not in top_k after reranking"), row(1, 2, source=1)],
    "citations": [{"number": 1}],
}


def test_reranking_is_shown_before_and_after():
    assert [r["rank"] for r in run_trace.before_reranking(TRACE)] == [2, 1]
    assert [r["rank"] for r in run_trace.after_reranking(TRACE)] == [1, 2]
    assert run_trace.movement(TRACE["retrieval"][1]) == 1
    assert run_trace.rejected_by_reranking(TRACE["retrieval"][0])
    assert [r["rank"] for r in run_trace.left_out(TRACE)] == [2]


def test_stage_boxes_sum_up_each_stage():
    cards = run_trace.stage_cards(TRACE)
    assert [c["outcome"] for c in cards] == [
        "None",
        "2 chunks retrieved",
        "2 reranked, best 1",
        "1 chunk, 40 tokens",
        "1 citation",
    ]
    assert cards[-1]["ms"] == 2000


def test_retrieve_and_keep_become_reranker_and_retrieval_settings():
    settings = to_api({**DEFAULTS, "retrieve": 30, "keep": 4, "multi_query": True})
    assert settings["retrieval"] == {"strategy": "dense", "parameters": {"top_k": 4}}
    assert settings["reranking"]["parameters"] == {"candidate_k": 30}
    assert settings["query_transformations"][0]["parameters"] == {"variants": 3}

    without = to_api({**DEFAULTS, "rerank": False, "keep": 40, "search": "mmr"})
    assert without["reranking"]["strategy"] == "none"
    assert without["retrieval"]["parameters"] == {"top_k": 40, "candidate_k": 80}


def test_a_saved_pipeline_fills_the_controls():
    values = {**DEFAULTS, "search": "hybrid", "retrieve": 25, "keep": 3, "rewrite": True}
    assert from_api(to_api(values)) == values

    chosen = {**values, "reranker_model": "BAAI/bge-reranker-base"}
    assert to_api(chosen)["reranking"]["parameters"]["model"] == "BAAI/bge-reranker-base"
    assert from_api(to_api(chosen)) == chosen


def test_means_follow_the_chosen_k():
    results = [
        {"metrics_by_k": {"doc_precision": [1.0, 0.5]}},
        {"metrics_by_k": {"doc_precision": [0.0, 0.5]}},
        {"metrics_by_k": {}},  # unanswerable: not counted
    ]
    assert scoring.mean_at(results, "doc", "precision", 1) == 0.5
    assert scoring.mean_at(results, "doc", "precision", 2) == 0.5
    assert scoring.mean_at(results, "passage", "precision", 1) is None
