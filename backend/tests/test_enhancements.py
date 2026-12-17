"""Query transformations, context expansion and compression."""

import pytest
from conftest import API, LEAVE, SERVER

from app.providers.llm.base import LLMError
from app.rag.compression import compress
from app.rag.transformations import (
    HydeParams,
    MultiQueryParams,
    RewriteParams,
    SearchQuery,
    hyde,
    multi_query,
    rewrite,
    without_duplicates,
)

QUESTION = [SearchQuery("q")]
# Parts of the transformation prompts, to tell the fake model what to answer.
REWRITE, MULTI, HYDE = "Rewrite the user", "You write search queries", "Write a short passage"


def texts(queries):
    return [q.text for q in queries]


def test_rewrite_replaces_or_keeps_the_question():
    ask = lambda system, user: '"better q"'  # noqa: E731
    assert texts(rewrite(QUESTION, RewriteParams(), ask)) == ["better q"]
    assert texts(rewrite(QUESTION, RewriteParams(include_original=True), ask)) == ["q", "better q"]
    assert rewrite(QUESTION, RewriteParams(), lambda s, u: "  ") == QUESTION


def test_multi_query_cleans_list_markers_and_limits_variants():
    answer = "1. first one\n\n- second one\n3) third one\n2024 budget"
    queries = multi_query(QUESTION, MultiQueryParams(variants=3), lambda s, u: answer)
    assert texts(queries) == ["q", "first one", "second one", "third one"]
    assert texts(without_duplicates([SearchQuery("A"), SearchQuery("a")])) == ["A"]


def test_hyde_adds_a_passage():
    queries = hyde(QUESTION, HydeParams(), lambda s, u: "An answer.")
    assert [(q.text, q.is_passage) for q in queries] == [("q", False), ("An answer.", True)]
    only = hyde(QUESTION, HydeParams(include_original=False), lambda s, u: "An answer.")
    assert texts(only) == ["An answer."]


def test_compression_keeps_relevant_sentences_in_order(embedder):
    text = f"{SERVER} {LEAVE} Lunch is at noon.\nVacation requests need approval."
    query = embedder.embed_query("vacation")
    assert compress(text, query, embedder, 0.5) == f"{LEAVE} Vacation requests need approval."
    assert compress(text, query, embedder, 1) == text
    table = "| a | b |\n| vacation | 1 |\n| server | 2 |"
    assert compress(table, query, embedder, 0.3) == table


def test_transformations_are_applied_traced_and_counted(client, indexed, ask, llm):
    llm.replies = {
        REWRITE: "server room cooling",
        MULTI: "vacation days\nholiday allowance",
        HYDE: "Staff receive twenty days of vacation.",
    }
    body = ask(
        query_transformations=[
            {"strategy": "rewrite", "parameters": {"include_original": True}},
            {"strategy": "multi_query"},
            {"strategy": "hyde"},
        ],
        debug=True,
    ).json()
    stages = body["stages"]
    assert [s["name"] for s in stages][:4] == ["query_transformation"] * 3 + ["retrieval"]
    assert stages[0]["details"]["revision"] == "fake-llm-1"
    assert stages[0]["details"]["input_tokens"] == 100
    searched = stages[3]["details"]["queries"]
    assert [q["origin"] for q in searched] == [
        "original",
        "rewrite",
        "multi_query",
        "multi_query",
        "hyde",
    ]
    assert "query_fusion_score" in body["retrieval"][0]["scores"]
    assert body["metrics"]["input_tokens"] == 400  # three transformations and the answer
    # The answer is still written for the user's own question.
    assert llm.prompts[-1][2].endswith("How many vacation days do employees receive?")


def test_disabled_transformation_is_recorded_but_not_run(client, indexed, ask, llm):
    body = ask(query_transformations=[{"strategy": "hyde", "enabled": False}], debug=True).json()
    assert body["stages"][0]["name"] == "retrieval" and len(llm.prompts) == 1
    run = client.get(f"{API}/runs/{body['run_id']}").json()
    assert run["config"]["query_transformations"] == []


def test_useless_output_and_model_failure(client, indexed, ask, llm):
    llm.replies = {REWRITE: ""}
    body = ask(query_transformations=[{"strategy": "rewrite"}]).json()
    assert "rewrite produced nothing new" in body["warnings"]

    llm.replies = {REWRITE: LLMError("model crashed")}
    response = ask(query_transformations=[{"strategy": "rewrite"}])
    assert response.status_code == 502
    run = client.get(f"{API}/runs/{response.json()['run_id']}").json()
    assert run["status"] == "failed" and run["error_details"] == "model crashed"


@pytest.mark.parametrize(
    "names", [["hyde", "rewrite"], ["hyde", "hyde"], ["magic"], ["multi_query", "rewrite"]]
)
def test_wrong_transformations_are_rejected(indexed, ask, names):
    assert ask(query_transformations=[{"strategy": n} for n in names]).status_code == 422


@pytest.fixture
def sectioned(client, collection_id, run_jobs):
    """One document cut into several parents with small children."""
    text = "\n\n".join(
        f"Vacation rule {i}: employees in group {i} receive vacation days. "
        f"Server note {i}: the server room of group {i} stays cold."
        for i in range(6)
    )
    document = client.post(
        f"{API}/collections/{collection_id}/documents", files={"file": ("rules.txt", text.encode())}
    ).json()["document_id"]
    chunking = {
        "strategy": "parent_child",
        "parameters": {"child_size": 30, "child_overlap": 0, "parent_size": 100},
    }
    client.post(f"{API}/collections/{collection_id}/index-builds", json={"chunking": chunking})
    run_jobs()
    return document


def test_parent_expansion_gives_the_model_the_parent(client, sectioned, ask, llm):
    body = ask(
        retrieval={"parameters": {"top_k": 1}}, context={"expand_parent": True}, debug=True
    ).json()
    [found] = body["retrieval"]
    assert len(found["context_text"]) > len(found["content"])
    assert found["content"] in found["context_text"]
    assert found["context_chunk_ids"] != [found["chunk_id"]]
    assert found["context_text"] in llm.prompts[-1][2]
    assert body["citations"][0]["chunk_id"] == found["chunk_id"]


def test_adjacent_chunks_and_compression(client, sectioned, ask):
    def context(**settings):
        response = ask(retrieval={"parameters": {"top_k": 1}}, context=settings, debug=True).json()
        return response["retrieval"][0]

    wide = context(adjacent_chunks=1)
    assert len(wide["context_chunk_ids"]) > 1 and wide["content"] in wide["context_text"]
    short = context(adjacent_chunks=1, compress=True)
    assert len(short["context_text"]) < len(wide["context_text"])


def test_deleting_the_document_clears_the_context_text(client, sectioned, ask):
    run_id = ask(context={"expand_parent": True}).json()["run_id"]
    assert client.get(f"{API}/runs/{run_id}/context").json()[0]["context_text"]
    client.delete(f"{API}/documents/{sectioned}")
    results = client.get(f"{API}/runs/{run_id}/retrieval").json()
    assert results and all(r["context_text"] is None and r["content"] is None for r in results)


def test_catalogue_lists_transformations(client):
    names = client.get(f"{API}/strategies/query-transformations").json()
    assert [s["name"] for s in names] == ["rewrite", "multi_query", "hyde"]
    assert not any(s["default"] for s in names)
