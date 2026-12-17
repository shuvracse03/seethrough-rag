"""Index builds, chunk inspection and vector search through the API."""

import uuid

import pytest

from app.db.models import Chunk, ChunkEmbedding, ParsedDocumentCache
from app.db.session import get_sessionmaker
from app.ingestion.indexers.pgvector import PgVectorStore
from app.providers.llm.base import LLMError

API = "/api/v1"
LEAVE = "Annual leave\n\n" + "Employees receive twenty days of paid vacation. " * 40
SERVER = "Server room\n\n" + "The cooling system keeps servers below the limit. " * 40


def upload(client, collection_id, name, text):
    response = client.post(
        f"{API}/collections/{collection_id}/documents", files={"file": (name, text.encode())}
    )
    assert response.status_code == 202
    return response.json()["document_id"]


@pytest.fixture
def documents(client, collection_id, run_jobs):
    ids = [
        upload(client, collection_id, "leave.txt", LEAVE),
        upload(client, collection_id, "server.txt", SERVER),
    ]
    run_jobs()
    return ids


@pytest.fixture
def build(client, collection_id, documents, run_jobs):
    def create(body=None):
        response = client.post(f"{API}/collections/{collection_id}/index-builds", json=body)
        assert response.status_code == 202, response.text
        run_jobs()
        return client.get(f"{API}/index-builds/{response.json()['index_build_id']}").json()

    return create


def count(model):
    with get_sessionmaker()() as db:
        return db.query(model).count()


def chunks_of(client, document_id, **params):
    return client.get(f"{API}/documents/{document_id}/chunks", params=params).json()


def test_default_build_end_to_end(client, documents, build):
    result = build()
    assert result["status"] == "succeeded", result
    assert result["chunking_strategy"] == "recursive"
    assert result["chunking_config"]["chunk_size"] == 512
    assert result["chunking_config"]["chunk_overlap"] == 64
    assert result["embedding_revision"] == "fake-1"
    assert {d["status"] for d in result["documents"]} == {"succeeded"}

    stats = client.get(f"{API}/index-builds/{result['id']}/stats").json()
    assert stats["chunk_count"] == count(Chunk) == count(ChunkEmbedding) > 0
    assert stats["document_count"] == 2

    document = client.get(f"{API}/documents/{documents[0]}").json()
    assert document["status"] == "indexed" and document["parser_name"] == "plaintext"
    assert document["chunking_config"]["strategy"] == "recursive"
    listing = chunks_of(client, documents[0])
    assert listing["total"] == len(listing["items"]) > 0
    assert listing["items"][0]["metadata"]["block_start"] == 0


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_each_strategy_with_custom_length(client, documents, build, strategy):
    parameters = (
        {"max_chunk_size": 60, "sentences_per_chunk": 3}
        if strategy == "sentence"
        else {"chunk_size": 60, "chunk_overlap": 12}
    )
    result = build({"chunking": {"strategy": strategy, "parameters": parameters}})
    assert result["status"] == "succeeded", result
    items = chunks_of(client, documents[0], index_build_id=result["id"])["items"]
    assert len(items) > 3
    assert max(c["token_count"] for c in items) <= 60


def test_chunk_filters_detail_and_neighbors(client, documents, build):
    result = build({"chunking": {"parameters": {"chunk_size": 60, "chunk_overlap": 0}}})
    items = chunks_of(client, documents[0], index_build_id=result["id"])["items"]
    assert [c["chunk_index"] for c in items] == list(range(len(items)))
    assert chunks_of(client, documents[0], limit=2, offset=1)["items"] == items[1:3]
    assert chunks_of(client, documents[0], page=1)["total"] == 0  # text files have no pages
    big = chunks_of(client, documents[0], min_tokens=50, max_tokens=60)["items"]
    assert big == [c for c in items if 50 <= c["token_count"] <= 60]

    assert client.get(f"{API}/chunks/{items[1]['id']}").json() == items[1]
    around = client.get(f"{API}/chunks/{items[1]['id']}/neighbors").json()
    assert (around["previous"], around["next"]) == (items[0], items[2])
    assert client.get(f"{API}/chunks/{uuid.uuid4()}").status_code == 404


def test_vector_search_is_scoped_to_one_build(documents, build, embedder):
    first = build({"chunking": {"parameters": {"chunk_size": 60, "chunk_overlap": 0}}})
    build()
    with get_sessionmaker()() as db:
        hits = PgVectorStore(db).search(
            embedder.embed_query("paid vacation days"), uuid.UUID(first["id"]), top_k=5
        )
    assert len(hits) == 5
    assert {str(chunk.index_build_id) for chunk, _ in hits} == {first["id"]}
    assert str(hits[0][0].document_id) == documents[0]
    assert [s for _, s in hits] == sorted([s for _, s in hits], reverse=True)


def test_activation(client, collection_id, documents, build):
    first, second = build(), build({"chunking": {"strategy": "fixed"}})
    for item in (first, second):
        assert client.post(f"{API}/index-builds/{item['id']}/activate").status_code == 200
    listing = client.get(f"{API}/collections/{collection_id}/index-builds").json()
    assert {b["id"]: b["is_active"] for b in listing["items"]} == {
        first["id"]: False,
        second["id"]: True,
    }
    assert chunks_of(client, documents[0])["items"][0]["index_build_id"] == second["id"]


def test_invalid_requests(client, collection_id, embedder, documents):
    url = f"{API}/collections/{collection_id}/index-builds"
    bad = client.post(
        url, json={"chunking": {"strategy": "fixed", "parameters": {"chunk_overlap": 999}}}
    )
    assert bad.status_code == 422 and bad.json()["errors"]
    assert client.post(url, json={"chunking": {"strategy": "magic"}}).status_code == 422
    assert client.post(url, json={"chunkng": {}}).status_code == 422
    empty = client.post(f"{API}/collections", json={"name": "empty"}).json()["id"]
    assert client.post(f"{API}/collections/{empty}/index-builds").status_code == 409
    assert client.get(f"{API}/collections/{collection_id}/index-builds").json()["total"] == 0


def test_failure_leaves_no_partial_index_and_retry_works(
    client, documents, build, embedder, run_jobs
):
    embedder.fail = True
    result = build()
    assert result["status"] == "failed"
    assert {d["error_details"] for d in result["documents"]} == {"embedding service down"}
    assert count(Chunk) == 0
    assert client.get(f"{API}/documents/{documents[0]}").json()["status"] == "failed"
    assert client.post(f"{API}/index-builds/{result['id']}/activate").status_code == 409

    embedder.fail = False
    [job] = client.get(f"{API}/jobs", params={"status": "failed"}).json()["items"]
    assert job["index_build_id"] == result["id"]
    assert client.post(f"{API}/jobs/{job['id']}/retry").status_code == 202
    run_jobs()
    assert client.get(f"{API}/index-builds/{result['id']}").json()["status"] == "succeeded"


def test_one_bad_document_fails_the_build(client, collection_id, documents, build, run_jobs):
    bad = upload(client, collection_id, "blank.txt", "   \n\n   ")
    run_jobs()
    result = build()
    assert result["status"] == "failed" and count(Chunk) == 0
    outcome = {d["document_id"]: d for d in result["documents"]}
    assert "no text" in outcome[bad]["error_details"]
    assert outcome[documents[0]]["status"] == "succeeded"
    assert outcome[documents[0]]["chunk_count"] == 0
    assert client.get(f"{API}/documents/{documents[0]}").json()["status"] == "uploaded"


def test_delete_cleans_index(client, collection_id, documents, build):
    build()
    assert client.delete(f"{API}/documents/{documents[0]}").status_code == 204
    with get_sessionmaker()() as db:
        assert {str(c.document_id) for c in db.query(Chunk)} == {documents[1]}
        assert {str(e.document_id) for e in db.query(ChunkEmbedding)} == {documents[1]}
    assert count(ParsedDocumentCache) == 1
    assert client.delete(f"{API}/collections/{collection_id}").status_code == 204
    assert count(Chunk) == count(ChunkEmbedding) == count(ParsedDocumentCache) == 0


def test_strategy_catalogue(client):
    names = [s["name"] for s in client.get(f"{API}/strategies/chunking").json()]
    assert names == [
        "fixed",
        "recursive",
        "sentence",
        "layout",
        "parent_child",
        "semantic",
        "contextual_header",
        "proposition",
    ]
    recursive = client.get(f"{API}/strategies/chunking/recursive").json()
    assert recursive["default"] and recursive["defaults"]["chunk_size"] == 512
    assert recursive["parameter_schema"]["properties"]["chunk_overlap"]["minimum"] == 0
    assert client.get(f"{API}/strategies/chunking/magic").status_code == 404
    assert client.get(f"{API}/strategies/parsers").status_code == 404


@pytest.mark.parametrize("target", ["documents", "collections"])
def test_delete_while_building(client, collection_id, documents, embedder, run_jobs, target):
    original = embedder.embed_documents

    def delete_then_embed(texts):
        embedder.embed_documents = original
        item = documents[0] if target == "documents" else collection_id
        if target == "collections" or "vacation" in texts[0] + texts[-1]:
            assert client.delete(f"{API}/{target}/{item}").status_code == 204
        else:
            embedder.embed_documents = delete_then_embed
        return original(texts)

    embedder.embed_documents = delete_then_embed
    created = client.post(f"{API}/collections/{collection_id}/index-builds").json()
    run_jobs()
    assert count(Chunk) == count(ChunkEmbedding) == 0
    job = client.get(f"{API}/jobs/{created['job_id']}")
    if target == "collections":
        assert job.status_code == 404 and count(ParsedDocumentCache) == 0
    else:
        assert job.json()["status"] == "failed" and count(ParsedDocumentCache) == 1


def test_reprocess_drops_parser_cache_and_keeps_chunks(client, documents, build, run_jobs):
    build()
    assert count(ParsedDocumentCache) == 2
    assert client.post(f"{API}/documents/{documents[0]}/reprocess").status_code == 202
    run_jobs()
    assert count(ParsedDocumentCache) == 1
    assert client.get(f"{API}/documents/{documents[0]}").json()["status"] == "indexed"
    assert chunks_of(client, documents[0])["total"] > 0


ALL = [
    "layout",
    "parent_child",
    "semantic",
    "contextual_header",
    "proposition",
]


@pytest.mark.parametrize("strategy", ALL)
def test_advanced_strategies_build(client, documents, build, strategy):
    result = build({"chunking": {"strategy": strategy}})
    assert result["status"] == "succeeded", result
    stats = client.get(f"{API}/index-builds/{result['id']}/stats").json()
    assert stats["chunk_count"] == count(ChunkEmbedding) > 0
    assert stats["chunk_count"] + stats["parent_count"] == count(Chunk)


@pytest.mark.parametrize("strategy", ["parent_child", "proposition"])
def test_parents_children_and_roles(client, documents, build, embedder, strategy):
    result = build({"chunking": {"strategy": strategy}})
    url = {"index_build_id": result["id"], "limit": 200}
    parents = chunks_of(client, documents[0], role="parent", **url)["items"]
    children = chunks_of(client, documents[0], role="child", **url)["items"]
    assert parents and children
    assert chunks_of(client, documents[0], role="chunk", **url)["total"] == 0

    around = client.get(f"{API}/chunks/{parents[0]['id']}/neighbors").json()
    assert [c["id"] for c in around["children"]] == [
        c["id"] for c in children if c["parent_chunk_id"] == parents[0]["id"]
    ]
    second = client.get(f"{API}/chunks/{children[1]['id']}/neighbors").json()
    assert second["previous"]["id"] == children[0]["id"]
    assert second["parent"]["id"] == children[1]["parent_chunk_id"]

    with get_sessionmaker()() as db:  # only children are searchable
        hits = PgVectorStore(db).search(
            embedder.embed_query("paid vacation"), uuid.UUID(result["id"]), top_k=100
        )
    assert {chunk.meta["role"] for chunk, _ in hits} == {"child"}
    assert client.delete(f"{API}/documents/{documents[0]}").status_code == 204


def test_header_is_embedded_but_not_stored_in_content(client, documents, build, embedder):
    seen = []
    original = embedder.embed_documents
    embedder.embed_documents = lambda texts: seen.extend(texts) or original(texts)
    result = build({"chunking": {"strategy": "contextual_header"}})
    item = chunks_of(client, documents[0], index_build_id=result["id"])["items"][0]
    header = item["metadata"]["context_prefix"]
    assert header == "leave" and not item["content"].startswith(header + "\n")
    assert f"{header}\n{item['content']}" in seen


def test_chunks_from_before_roles_still_count(client, documents, build):
    result = build()
    with get_sessionmaker()() as db:
        for chunk in db.query(Chunk):
            chunk.meta = {k: v for k, v in chunk.meta.items() if k != "role"}
        db.commit()
    stats = client.get(f"{API}/index-builds/{result['id']}/stats").json()
    assert stats["chunk_count"] == count(Chunk) and stats["parent_count"] == 0
    assert chunks_of(client, documents[0], role="chunk")["total"] > 0


def test_model_failure_fails_the_build(client, documents, build, llm):
    def boom(_):
        raise LLMError("model not available")

    llm.reply = boom
    result = build({"chunking": {"strategy": "proposition"}})
    assert result["status"] == "failed" and count(Chunk) == 0
    assert result["documents"][0]["error_details"] == "model not available"
