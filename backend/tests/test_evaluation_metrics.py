"""The metric, import and comparison logic on its own."""

import math

import pytest

from app.core.exceptions import InvalidConfigError
from app.evaluation import metrics as measure
from app.evaluation.comparison import compare, to_csv
from app.evaluation.config import EvaluationConfig
from app.evaluation.importer import parse_file
from app.evaluation.judge import judge_answer
from app.evaluation.summary import summarise
from app.providers.llm.base import LLMError


def test_ranking_metrics_by_hand():
    # Relevant items at positions 2 and 4, out of 3 that exist.
    scores = measure.ranking_metrics([set(), {"a"}, set(), {"b"}], total=3, k=4)
    assert scores["hit_rate"] == 1
    assert scores["recall"] == pytest.approx(2 / 3)
    assert scores["precision"] == pytest.approx(2 / 4)
    assert scores["mrr"] == pytest.approx(1 / 2)
    assert scores["map"] == pytest.approx((1 / 2 + 2 / 4) / 3)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert scores["ndcg"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)


def test_finding_the_same_item_twice_earns_nothing_extra():
    scores = measure.ranking_metrics([{"a"}, {"a"}], total=2, k=2)
    assert scores["recall"] == 0.5 and scores["ndcg"] < 1 and scores["precision"] == 1
    nothing = measure.ranking_metrics([set()], total=1, k=1)
    assert set(nothing.values()) == {0.0}


def result(document, text):
    return measure.Result({document}, text)


def test_document_and_passage_levels():
    results = [
        result("b.txt", "unrelated"),
        result("a.txt", "Staff get TWENTY days\nof leave each year."),
        result("a.txt", "more of a"),
    ]
    scores = measure.retrieval_metrics(results, ["a.txt"], ["twenty days of leave"], k=5)
    assert scores["doc_mrr"] == 0.5 and scores["passage_mrr"] == 0.5
    assert scores["doc_precision"] == pytest.approx(1 / 5)  # a.txt counts once
    assert scores["passage_recall"] == 1
    assert measure.retrieval_metrics(results, [], [], k=5) == {}


def test_a_small_chunk_inside_a_passage_counts():
    passage = "Full-time employees receive twenty days of paid annual leave each year."
    assert measure.passages_in(passage[:50], [passage]) == {0}
    assert measure.passages_in("days", [passage]) == set()


def test_citation_metrics():
    assert measure.citation_coverage("Twenty days [1]. Carried over [2]. Ask HR.") == 2 / 3
    assert measure.citation_coverage("Twenty days. [1]") == 1
    cited = [result("a", "x"), result("b", "y")]
    assert measure.citation_correctness(cited, ["a"], []) == 0.5
    assert measure.citation_correctness([], ["a"], []) == 0


def test_judge_scores_are_scaled_and_checked(llm):
    from app.providers.llm.ollama import OllamaChat

    llm.reply = lambda user: {"faithfulness": 5, "answer_relevance": 3, "reason": "ok"}
    scores, reason = judge_answer(OllamaChat("http://x"), "m", "q", "a", ["s"], None)
    assert scores == {"faithfulness": 1.0, "answer_relevance": 0.5} and reason == "ok"
    llm.reply = lambda user: {"reason": "no scores"}
    with pytest.raises(LLMError):
        judge_answer(OllamaChat("http://x"), "m", "q", "a", ["s"], "reference")


def test_import_jsonl_and_csv():
    jsonl = (
        b'{"question": "q1", "relevant_documents": ["a.txt"]}\n\n'
        b'{"question": "q2", "answerable": false}'
    )
    assert [i.question for i in parse_file("d.jsonl", jsonl)] == ["q1", "q2"]
    csv_text = (
        "question,relevant_documents,relevant_passages,answerable\n"
        'q1,a.txt;b.txt,"one, two||three",true\nq2,,,false\n'
    ).encode("utf-8-sig")
    first, second = parse_file("d.csv", csv_text)
    assert first.relevant_documents == ["a.txt", "b.txt"]
    assert first.relevant_passages == ["one, two", "three"] and not second.answerable


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("d.jsonl", b'{"question": "ok"}\nnot json'),
        ("d.jsonl", b'{"question": "q", "answerable": false, "relevant_documents": ["a"]}'),
        ("d.csv", b"question,typo\nq,x\n"),
        ("d.csv", b"question\n"),
        ("d.xlsx", b"x"),
        ("d.jsonl", b"\xff\xfe\x00"),
    ],
)
def test_bad_imports_are_rejected(name, content):
    with pytest.raises(InvalidConfigError):
        parse_file(name, content)


def outcome(item, value, answer="=HYPERLINK(1)"):
    return {
        "item_id": item,
        "question": "+question",
        "metrics": {"doc_recall": value},
        "answer": answer,
        "abstained": False,
        "failures": [],
        "error": None,
        "run_id": None,
    }


def test_comparison_reports_regressions_and_safe_csv():
    variants = [
        {"label": label, "evaluation_id": label, "config": {}, "summary": {}, "results": rows}
        for label, rows in (("base", [outcome("1", 1.0)]), ("new", [outcome("1", 0.5)]))
    ]
    comparison = compare(variants)
    [question] = comparison["questions"]
    assert question["regressions"] == [
        {"label": "new", "metric": "doc_recall", "baseline": 1.0, "value": 0.5}
    ]
    text = to_csv(comparison)
    assert "'+question" in text and "'=HYPERLINK(1)" in text


def test_summary_needs_enough_samples_for_percentiles():
    row = {
        "metrics": {"m": 1.0},
        "error": None,
        "latency_ms": 100,
        "input_tokens": 1000,
        "output_tokens": 100,
        "candidates": 5,
        "stages": [{"name": "retrieval", "duration_ms": 10}] * 2,
    }
    failed = {**row, "error": "x", "metrics": {}}
    config = EvaluationConfig(price_per_million_input_tokens=1)
    summary = summarise([row, row, failed], config)
    assert summary["errors"] == 1 and summary["metrics"]["m"] == {"mean": 1.0, "count": 2}
    assert set(summary["latency_ms"]) == {"mean", "p50"}
    assert summary["stage_mean_ms"] == {"retrieval": 20}
    assert summary["estimated_cost"] == 0.002
