"""Asking questions and inspecting the saved runs, with fake models."""

import uuid

import pytest
from conftest import LEAVE, SERVER

from app.db.models import QueryRun
from app.db.session import get_sessionmaker
from app.providers.llm.base import LLMError
from app.rag.prompt import ABSTAIN_ANSWER

API = "/api/v1"


def test_answer_with_citation_and_full_trace(client, indexed, ask, llm):
    response = ask(debug=True)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == llm.answer and not body["abstained"]
    assert body["index_build_id"] == indexed["build"] and body["warnings"] == []
    [citation] = body["citations"]
    assert citation["document_name"] == "leave.txt"
    assert citation["document_id"] == indexed["documents"]["leave.txt"]
    assert body["metrics"]["input_tokens"] == 100
    assert [s["name"] for s in body["stages"]] == [
        "retrieval",
        "context",
        "generation",
        "citations",
    ]
    assert [r["source_number"] for r in body["retrieval"]] == [1, 2]
    assert body["retrieval"][0]["score"] > body["retrieval"][1]["score"]

    model, _, user = llm.prompts[0]
    assert model == "qwen2.5:7b-instruct" and LEAVE in user

    run = client.get(f"{API}/runs/{body['run_id']}").json()
    assert run["status"] == "succeeded" and run["answer"] == llm.answer
    assert run["config"]["retrieval"]["parameters"]["top_k"] == 5
    assert run["config"]["generation"]["model"] == "qwen2.5:7b-instruct"
    assert run["prompt_version"] == "v1" and run["chat_model_revision"] == "fake-llm-1"
    assert run["embedding_revision"] == "fake-1" and run["app_version"]
    trace = client.get(body["trace_url"]).json()
    assert len(trace["stages"]) == 4 and len(trace["retrieval"]) == 2
    context = client.get(f"{API}/runs/{body['run_id']}/context").json()
    assert [c["content"] for c in context] == [LEAVE, SERVER]
    assert client.get(f"{API}/runs").json()["total"] == 1


def test_settings_are_applied(indexed, ask, llm):
    body = ask(
        retrieval={"parameters": {"top_k": 1}}, generation={"model": "llama3.2"}, debug=True
    ).json()
    assert len(body["retrieval"]) == 1 and llm.prompts[0][0] == "llama3.2"


def test_model_abstains(indexed, ask, llm):
    llm.answer = ABSTAIN_ANSWER
    body = ask("What is the parking fee?").json()
    assert body["abstained"] and body["citations"] == [] and body["warnings"] == []


def test_no_evidence_means_no_model_call(indexed, ask, llm):
    body = ask(retrieval={"parameters": {"score_threshold": 1.0}}).json()
    assert body["abstained"] and body["answer"] == ABSTAIN_ANSWER
    assert llm.prompts == [] and body["metrics"]["input_tokens"] == 0


def test_model_failure_is_saved_and_inspectable(client, indexed, ask, llm):
    llm.answer = LLMError("model crashed")
    response = ask()
    assert response.status_code == 502
    run = client.get(f"{API}/runs/{response.json()['run_id']}").json()
    assert run["status"] == "failed" and run["error_details"] == "model crashed"
    trace = client.get(f"{API}/runs/{run['id']}/trace").json()
    assert trace["stages"][-1]["details"]["error"] == "model crashed"
    assert len(trace["retrieval"]) == 2


def test_build_selection(client, collection_id, indexed, ask, run_jobs):
    second = client.post(f"{API}/collections/{collection_id}/index-builds").json()
    run_jobs()
    assert ask().json()["index_build_id"] == second["index_build_id"]  # newest
    client.post(f"{API}/index-builds/{indexed['build']}/activate")
    assert ask().json()["index_build_id"] == indexed["build"]  # active wins
    chosen = ask(index_build_id=second["index_build_id"]).json()
    assert chosen["index_build_id"] == second["index_build_id"]


def test_requests_that_cannot_run(client, collection_id, ask, embedder, run_jobs):
    assert ask().status_code == 409  # no index build yet
    assert ask(index_build_id=str(uuid.uuid4())).status_code == 404
    assert ask(query="  ").status_code == 422
    assert ask(retrieval={"parameters": {"top_k": 0}}).status_code == 422
    assert ask(retrieval={"top_k": 3}).status_code == 422  # belongs under "parameters"
    assert ask(query=". " * 1900 + "?").status_code == 409  # too many tokens
    missing = client.post(f"{API}/query", json={"collection_id": str(uuid.uuid4()), "query": "q"})
    assert missing.status_code == 404
    assert client.get(f"{API}/runs/{uuid.uuid4()}/trace").status_code == 404


def test_changed_embedding_model_is_refused(indexed, ask, embedder):
    embedder.revision = lambda: "fake-2"
    response = ask()
    assert response.status_code == 409 and "new index build" in response.json()["detail"]


def test_deleting_a_document_removes_its_text_from_old_runs(client, indexed, ask):
    run_id = ask().json()["run_id"]
    client.delete(f"{API}/documents/{indexed['documents']['leave.txt']}")
    results = client.get(f"{API}/runs/{run_id}/retrieval").json()
    assert [r["content"] for r in results] == [None, SERVER]


@pytest.mark.parametrize("target", ["documents", "collections"])
def test_delete_while_the_model_is_answering(client, collection_id, indexed, ask, llm, target):
    original = llm.generate

    def delete_then_answer(*args):
        item = indexed["documents"]["leave.txt"] if target == "documents" else collection_id
        assert client.delete(f"{API}/{target}/{item}").status_code == 204
        return original(*args)

    llm.generate = delete_then_answer
    response = ask()
    if target == "collections":
        assert response.status_code == 404
        with get_sessionmaker()() as db:
            assert db.query(QueryRun).count() == 0
    else:
        assert response.status_code == 200
        results = client.get(f"{API}/runs/{response.json()['run_id']}/retrieval").json()
        assert results[0]["chunk_id"] is None and results[0]["content"] is None
