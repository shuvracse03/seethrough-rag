"""Retrieval and reranking strategies: the pure logic, then through the API."""

import uuid
from types import SimpleNamespace

import pytest
from conftest import API, LEAVE, SERVER

from app.rag.reranking.base import RerankError
from app.rag.reranking.cross_encoder import CrossEncoderReranker
from app.rag.reranking.rerank import (
    LOW_RERANK_SCORE,
    NOT_IN_TOP_K,
    CrossEncoderParams,
    rerank,
)
from app.rag.retrieval.base import Candidate, number_ranks
from app.rag.retrieval.hybrid import fuse
from app.rag.retrieval.mmr import mmr_order


def candidates(*names, score_name="dense_score"):
    """A ranked result list of fake chunks, one per name."""
    result = [
        Candidate(SimpleNamespace(id=name, content=name, meta={}), 1.0, scores={score_name: 1.0})
        for name in names
    ]
    return number_ranks(result)


def test_fusion_rewards_chunks_found_by_both_lists():
    dense = candidates("a", "b", "c")
    lexical = candidates("c", "d", score_name="bm25_score")
    fused = fuse([(dense, 1), (lexical, 1)], rrf_k=60)
    assert [c.chunk.id for c in fused] == ["c", "a", "b", "d"]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)
    assert set(fused[0].scores) == {"dense_score", "bm25_score", "rrf_score"}


def test_fusion_weights():
    dense, lexical = candidates("a"), candidates("b")
    assert [c.chunk.id for c in fuse([(dense, 1), (lexical, 3)], 60)] == ["b", "a"]
    assert [c.chunk.id for c in fuse([(dense, 1), (lexical, 0)], 60)] == ["a"]


def test_mmr_trades_relevance_for_variety():
    # Items 0 and 1 are identical; item 2 is different and slightly less relevant.
    relevance, vectors = [0.9, 0.89, 0.6], [[1, 0], [1, 0], [0, 1]]
    assert mmr_order(relevance, vectors, 2, lambda_mult=1) == [0, 1]
    assert mmr_order(relevance, vectors, 2, lambda_mult=0.5) == [0, 2]
    assert mmr_order([], [], 3, 0.5) == []


def test_rerank_reorders_and_reports_what_it_drops():
    found = candidates("leave", "server", "other")
    scores = SimpleNamespace(score=lambda query, texts, batch_size: [0.2, 0.9, 0.1])
    ordered, dropped = rerank(scores, "q", found, 2, CrossEncoderParams(score_threshold=0.15))
    assert [c.chunk.id for c in ordered] == ["server", "leave", "other"]
    assert dropped == {3: LOW_RERANK_SCORE}
    assert ordered[0].scores["retrieval_rank"] == 2 and ordered[0].score == 0.9
    _, dropped = rerank(scores, "q", candidates("a", "b", "c"), 1, CrossEncoderParams())
    assert dropped == {2: NOT_IN_TOP_K, 3: NOT_IN_TOP_K}


def search(ask, query, strategy, **parameters):
    """Run a query with one retrieval strategy and return the debug response."""
    response = ask(query, retrieval={"strategy": strategy, "parameters": parameters}, debug=True)
    assert response.status_code == 200, response.text
    return response.json()


def test_bm25_matches_stemmed_words_only(indexed, ask, embedder):
    # "vacations" matches "vacation"; nothing else is shared with the server text.
    body = search(ask, "vacations?", "bm25")
    [found] = body["retrieval"]
    assert found["content"] == LEAVE and found["scores"]["bm25_score"] > 0
    nothing = search(ask, "zebra", "bm25")
    assert nothing["retrieval"] == [] and nothing["abstained"]


def test_bm25_prefers_more_and_rarer_words(indexed, ask):
    body = search(ask, "the server room and vacation", "bm25")
    assert [r["content"] for r in body["retrieval"]] == [SERVER, LEAVE]


def test_bm25_does_not_need_the_embedding_model(indexed, ask, embedder):
    embedder.revision = lambda: "changed"
    assert search(ask, "vacation", "bm25")["retrieval"]


def test_hybrid_keeps_every_score_and_traces_both_lists(client, indexed, ask):
    body = search(ask, "server room", "hybrid")
    best = body["retrieval"][0]
    assert best["content"] == SERVER
    assert {"dense_score", "dense_rank", "bm25_score", "rrf_score"} <= set(best["scores"])
    details = body["stages"][0]["details"]["queries"][0]
    assert len(details["dense_results"]) == 2 and len(details["bm25_results"]) == 1
    run = client.get(f"{API}/runs/{body['run_id']}").json()
    assert run["config"]["retrieval"]["strategy"] == "hybrid"
    assert run["config"]["retrieval"]["parameters"]["rrf_k"] == 60


def test_mmr_through_the_api(indexed, ask):
    body = search(ask, "vacation", "mmr", top_k=1)
    assert [r["content"] for r in body["retrieval"]] == [LEAVE]


@pytest.mark.parametrize("strategy", ["dense", "bm25", "hybrid", "mmr"])
def test_reranking_with_every_retrieval_strategy(indexed, ask, reranker, strategy):
    response = ask(
        "server room and vacation",
        retrieval={"strategy": strategy, "parameters": {"top_k": 1}},
        reranking={"strategy": "cross_encoder"},
        debug=True,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    first, second = body["retrieval"]
    assert first["content"] == SERVER and first["source_number"] == 1
    assert second["source_number"] is None and second["excluded_reason"] == NOT_IN_TOP_K
    assert first["scores"]["rerank_score"] == 1 and "retrieval_rank" in first["scores"]
    assert [s["name"] for s in body["stages"]][:3] == ["retrieval", "reranking", "context"]
    assert body["stages"][1]["details"]["revision"] == "fake-rerank-1"
    assert reranker.calls[0][0] == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_reranker_failure_is_saved(client, indexed, ask, reranker, monkeypatch):
    def fail(*args):
        raise RerankError("out of memory")

    monkeypatch.setattr(CrossEncoderReranker, "score", fail)
    response = ask(reranking={"strategy": "cross_encoder"})
    assert response.status_code == 502
    run = client.get(f"{API}/runs/{response.json()['run_id']}").json()
    assert run["status"] == "failed" and run["error_details"] == "out of memory"


@pytest.mark.parametrize(
    "body",
    [
        {"retrieval": {"strategy": "magic"}},
        {"retrieval": {"strategy": "bm25", "parameters": {"score_threshold": 0.5}}},
        {"retrieval": {"strategy": "mmr", "parameters": {"top_k": 9, "candidate_k": 3}}},
        {"retrieval": {"strategy": "hybrid", "parameters": {"dense_weight": 0, "bm25_weight": 0}}},
        {"reranking": {"strategy": "cross_encoder", "parameters": {"model": "someone/else"}}},
        {"reranking": {"strategy": "cross_encoder", "parameters": {"candidate_k": 2}}},
        {"reranking": {"strategy": "none", "parameters": {"candidate_k": 2}}},
    ],
)
def test_invalid_choices_are_rejected(client, collection_id, indexed, ask, body):
    assert ask(**body).status_code == 422
    assert client.get(f"{API}/runs").json()["total"] == 0


def test_catalogue(client):
    everything = client.get(f"{API}/strategies").json()
    assert [s["name"] for s in everything["retrieval"]] == ["dense", "bm25", "hybrid", "mmr"]
    assert [s["name"] for s in everything["reranking"]] == ["none", "cross_encoder"]
    hybrid = client.get(f"{API}/strategies/retrieval/hybrid").json()
    assert hybrid["defaults"]["rrf_k"] == 60 and hybrid["applies_at"] == "query"
    assert client.get(f"{API}/strategies/retrieval/{uuid.uuid4()}").status_code == 404
    assert client.get(f"{API}/strategies/unknown").status_code == 404
