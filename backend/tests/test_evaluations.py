"""Pipelines, datasets, evaluations and experiments through the API, with fake models."""

import uuid

import pytest
from conftest import API, LEAVE

from app.evaluation.judge import JUDGE_PROMPT_VERSION
from app.providers.llm.base import LLMError

QUESTIONS = [
    {
        "question": "How many vacation days do employees receive?",
        "reference_answer": "Twenty days.",
        "relevant_documents": ["leave.txt"],
        "relevant_passages": ["twenty days of paid vacation"],
    },
    {"question": "zebra parking fee", "answerable": False},
]


@pytest.fixture
def dataset(client):
    """A dataset with one answerable and one unanswerable question."""
    created = client.post(f"{API}/datasets", json={"name": "golden"}).json()
    response = client.post(f"{API}/datasets/{created['id']}/items", json={"items": QUESTIONS})
    assert response.json() == {"added": 2, "item_count": 2}, response.text
    return created["id"]


def pipeline(client, name, **config):
    response = client.post(f"{API}/pipelines", json={"name": name, "config": config})
    assert response.status_code == 201, response.text
    return response.json()


def evaluate(client, collection_id, dataset, run_jobs, **body):
    response = client.post(
        f"{API}/evaluations",
        json={"collection_id": collection_id, "dataset_id": dataset, **body},
    )
    assert response.status_code == 202, response.text
    run_jobs()
    return client.get(f"{API}/evaluations/{response.json()['id']}").json()


def test_pipelines_are_versioned_and_validated(client):
    first = pipeline(client, "hybrid", retrieval={"strategy": "hybrid"})
    assert first["config"]["retrieval"]["parameters"]["rrf_k"] == 60
    assert first["config"]["generation"]["model"] == "qwen2.5:7b-instruct"
    second = client.patch(f"{API}/pipelines/{first['id']}", json={"config": {}}).json()
    assert second["version"] == 2 and second["id"] != first["id"]
    assert client.get(f"{API}/pipelines/{first['id']}").json() == first
    assert client.get(f"{API}/pipelines").json()["total"] == 2
    assert client.post(f"{API}/pipelines", json={"name": "hybrid"}).status_code == 409

    preview = client.post(f"{API}/pipelines/preview", json={"reranking": {"strategy": "none"}})
    assert preview.json()["stages"] == ["retrieval:dense", "context", "generation", "citations"]
    bad = client.post(f"{API}/pipelines/validate", json={"retrieval": {"strategy": "magic"}})
    assert bad.status_code == 422


def test_evaluation_scores_each_question(client, collection_id, indexed, dataset, run_jobs, llm):
    body = evaluate(client, collection_id, dataset, run_jobs, evaluation={"k": 2})
    assert body["status"] == "succeeded", body
    assert body["completed_questions"] == 2
    assert body["snapshot"]["documents"] == 2 and body["snapshot"]["corpus_hash"]
    assert body["index_build_id"] == indexed["build"]
    summary = body["summary"]
    assert summary["errors"] == 0
    assert summary["metrics"]["doc_recall"] == {"mean": 1.0, "count": 1}
    assert summary["metrics"]["passage_mrr"]["mean"] == 1.0
    assert summary["metrics"]["context_recall"]["mean"] == 1.0

    answerable, unanswerable = client.get(f"{API}/evaluations/{body['id']}/results").json()
    assert answerable["metrics"]["citation_correctness"] == 1
    assert answerable["metrics"]["abstention_correct"] == 1 and answerable["failures"] == []
    assert client.get(f"{API}/runs/{answerable['run_id']}").json()["query"]
    # Every k is saved, so it can be changed later. Two documents, one relevant.
    assert answerable["metrics_by_k"]["doc_recall"] == [1.0] * 50
    assert answerable["metrics_by_k"]["doc_precision"][:2] == [1.0, 0.5]
    assert answerable["metrics_by_k"]["doc_precision"][1] == answerable["metrics"]["doc_precision"]
    assert unanswerable["metrics_by_k"] == {}
    # The fake model answers everything, so the unanswerable question is a failure.
    assert unanswerable["failures"] == ["should have abstained"]
    failures = client.get(f"{API}/evaluations/{body['id']}/failures").json()
    assert [f["question"] for f in failures] == ["zebra parking fee"]


def test_judge(client, collection_id, indexed, dataset, run_jobs, llm):
    llm.reply = lambda user: {
        "faithfulness": 5,
        "answer_relevance": 5,
        "correctness": 2,
        "completeness": 3,
        "reason": "Partly right.",
    }
    body = evaluate(
        client, collection_id, dataset, run_jobs, evaluation={"judge": {"enabled": True}}
    )
    assert body["snapshot"]["judge_prompt_version"] == JUDGE_PROMPT_VERSION
    assert body["config"]["judge"]["model"] == "qwen2.5:7b-instruct"
    first, _ = client.get(f"{API}/evaluations/{body['id']}/results").json()
    assert first["metrics"]["correctness"] == 0.25 and first["failures"] == ["low correctness"]
    assert first["judge_reason"] == "Partly right."
    assert len(llm.calls) == 1 and LEAVE in llm.calls[0]  # not for the unanswerable one


def test_failing_questions_are_recorded(client, collection_id, indexed, dataset, run_jobs, llm):
    llm.answer = LLMError("model crashed")
    body = evaluate(client, collection_id, dataset, run_jobs)
    assert body["status"] == "succeeded" and body["summary"]["errors"] == 2
    first = client.get(f"{API}/evaluations/{body['id']}/results").json()[0]
    assert first["error"] == "model crashed" and first["run_id"]
    # The search worked, so its scores are kept; nothing is claimed about an answer.
    assert first["metrics"]["doc_recall"] == 1 and first["metrics_by_k"]["doc_recall"]
    assert "abstention_correct" not in first["metrics"]


def test_an_interrupted_evaluation_continues(
    client, collection_id, indexed, dataset, run_jobs, llm, queued
):
    original, asked = llm.generate, []

    def crash_on_second(*args):
        asked.append(args)
        if len(asked) == 2:
            raise RuntimeError("worker bug")
        return original(*args)

    llm.generate = crash_on_second
    body = evaluate(client, collection_id, dataset, run_jobs)
    assert body["status"] == "failed" and body["completed_questions"] == 1

    jobs = client.get(f"{API}/jobs", params={"status": "failed"}).json()["items"]
    assert [j["evaluation_id"] for j in jobs] == [body["id"]]
    client.post(f"{API}/jobs/{jobs[0]['id']}/retry")
    run_jobs()
    done = client.get(f"{API}/evaluations/{body['id']}").json()
    assert done["status"] == "succeeded" and done["completed_questions"] == 2
    assert len(asked) == 3  # the first question was not asked again


def test_used_datasets_are_frozen(client, collection_id, indexed, dataset, run_jobs):
    evaluate(client, collection_id, dataset, run_jobs)
    more = {"items": [{"question": "another"}]}
    assert client.post(f"{API}/datasets/{dataset}/items", json=more).status_code == 409
    assert client.delete(f"{API}/datasets/{dataset}").status_code == 409

    copy = client.post(f"{API}/datasets/{dataset}/versions").json()
    assert (copy["version"], copy["locked"], copy["item_count"]) == (2, False, 2)
    assert client.post(f"{API}/datasets/{copy['id']}/items", json=more).status_code == 201
    item = client.get(f"{API}/datasets/{copy['id']}/items").json()[0]
    assert client.delete(f"{API}/datasets/{copy['id']}/items/{item['id']}").status_code == 204
    assert client.delete(f"{API}/datasets/{copy['id']}").status_code == 204


def test_import_and_validate(client, collection_id, indexed):
    dataset = client.post(f"{API}/datasets", json={"name": "imported"}).json()["id"]
    rows = (
        b'{"question": "a", "relevant_documents": ["missing.txt"]}\n'
        b'{"question": "b", "relevant_passages": ["no such words"]}\n'
    )
    response = client.post(f"{API}/datasets/{dataset}/import", files={"file": ("d.jsonl", rows)})
    assert response.json()["item_count"] == 2, response.text
    report = client.post(
        f"{API}/datasets/{dataset}/validate", json={"collection_id": collection_id}
    ).json()
    assert not report["valid"] and "missing.txt" in report["errors"][0]
    assert "no chunk contains" in report["warnings"][0]
    refused = client.post(
        f"{API}/evaluations", json={"collection_id": collection_id, "dataset_id": dataset}
    )
    assert refused.status_code == 422 and refused.json()["missing"] == ["missing.txt"]
    assert not client.get(f"{API}/datasets/{dataset}").json()["locked"]


def test_experiment_compares_three_pipelines(client, collection_id, indexed, dataset, run_jobs):
    variants = [
        {"label": name, "pipeline_id": pipeline(client, name, retrieval={"strategy": name})["id"]}
        for name in ("dense", "bm25", "hybrid")
    ]
    created = client.post(
        f"{API}/experiments",
        json={
            "name": "retrieval",
            "collection_id": collection_id,
            "dataset_id": dataset,
            "variants": variants,
        },
    )
    assert created.status_code == 201, created.text
    experiment = created.json()["id"]
    assert client.get(f"{API}/experiments/{experiment}/results").status_code == 409

    started = client.post(f"{API}/experiments/{experiment}/run").json()
    assert len(started["evaluation_ids"]) == 3
    assert client.post(f"{API}/experiments/{experiment}/run").status_code == 409  # running
    run_jobs()

    results = client.get(f"{API}/experiments/{experiment}/results").json()
    assert results["baseline"] == "dense" and results["warnings"] == []
    assert [v["label"] for v in results["variants"]] == ["dense", "bm25", "hybrid"]
    assert set(results["questions"][0]["variants"]) == {"dense", "bm25", "hybrid"}
    detail = client.get(f"{API}/experiments/{experiment}").json()
    assert [e["status"] for e in detail["evaluations"]] == ["succeeded"] * 3

    report = client.get(f"{API}/experiments/{experiment}/report", params={"format": "csv"})
    assert "attachment" in report.headers["content-disposition"]
    assert report.text.count("\n") == 7  # header + 2 questions x 3 variants
    same = client.post(
        f"{API}/experiments/compare", json={"evaluation_ids": started["evaluation_ids"][:2]}
    )
    assert same.status_code == 200

    assert client.delete(f"{API}/collections/{collection_id}").status_code == 204
    assert client.get(f"{API}/experiments").json()["total"] == 0


def test_different_corpora_are_flagged(client, collection_id, indexed, dataset, run_jobs):
    first = evaluate(client, collection_id, dataset, run_jobs)
    client.post(
        f"{API}/collections/{collection_id}/documents",
        files={"file": ("new.txt", b"A new document about badges.")},
    )
    client.post(f"{API}/collections/{collection_id}/index-builds")
    run_jobs()
    second = evaluate(client, collection_id, dataset, run_jobs)
    ids = {"evaluation_ids": [first["id"], second["id"]]}
    assert client.post(f"{API}/experiments/compare", json=ids).status_code == 409
    allowed = client.post(
        f"{API}/experiments/compare", json={**ids, "allow_different_corpus": True}
    ).json()
    assert "different documents" in allowed["warnings"][0]


def test_missing_things(client, collection_id):
    empty = client.post(f"{API}/datasets", json={"name": "empty"}).json()["id"]
    body = {"collection_id": collection_id, "dataset_id": empty}
    assert client.post(f"{API}/evaluations", json=body).status_code == 409  # no build
    for path in ("evaluations", "datasets", "experiments", "pipelines"):
        assert client.get(f"{API}/{path}/{uuid.uuid4()}").status_code == 404
