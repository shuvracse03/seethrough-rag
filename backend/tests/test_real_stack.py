"""Real Docling and real Ollama. Slow, so opt in with RUN_INTEGRATION=1."""

import os

import pytest
from sample_files import FACT, make_all, make_scanned_pdf

from app.db.session import get_sessionmaker
from app.evaluation.judge import judge_answer
from app.ingestion.embeddings.factory import get_embedding_model
from app.ingestion.indexers.pgvector import PgVectorStore
from app.providers.llm.ollama import OllamaChat
from app.rag.reranking.cross_encoder import CrossEncoderReranker
from app.services import ingestion_service
from app.storage.local import LocalStorage

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1"
)
API = "/api/v1"


@pytest.fixture
def index(client, collection_id, queued, tmp_path):
    """Upload files and build an index with the real parser and embedding model."""

    def build(paths, body=None):
        ids = {}
        for path in paths:
            response = client.post(
                f"{API}/collections/{collection_id}/documents",
                files={"file": (path.name, path.read_bytes())},
            )
            assert response.status_code == 202, response.text
            ids[path.name] = response.json()["document_id"]
        created = client.post(f"{API}/collections/{collection_id}/index-builds", json=body).json()
        with get_sessionmaker()() as db:
            storage = LocalStorage(tmp_path)
            llm = OllamaChat("http://localhost:11434")
            ingestion_service.build_index(db, storage, get_embedding_model(), llm, queued[-1])
        queued.clear()
        return client.get(f"{API}/index-builds/{created['index_build_id']}").json(), ids

    return build


def chunks_of(client, document_id):
    return client.get(f"{API}/documents/{document_id}/chunks").json()["items"]


def test_every_format(client, index, tmp_path):
    folder = tmp_path / "samples"
    folder.mkdir()
    build, ids = index(make_all(folder).values())
    assert build["status"] == "succeeded", build["documents"]
    assert len(build["embedding_revision"]) == 64

    text = {name: "\n".join(c["content"] for c in chunks_of(client, i)) for name, i in ids.items()}
    for name, content in text.items():
        expected = "Senior" if name.endswith(("csv", "xlsx")) else "twenty days"
        assert expected in content, (name, content)
    assert "Senior" in text["sample.pdf"] and "Senior" in text["sample.docx"]

    pdf = chunks_of(client, ids["sample.pdf"])
    assert sorted({p for c in pdf for p in c["metadata"]["pages"]}) == [1, 2]
    assert pdf[0]["metadata"]["headings"] == ["Leave Policy"]

    with get_sessionmaker()() as db:
        model = get_embedding_model()
        hits = PgVectorStore(db).search(
            model.embed_query("How much vacation do staff get?"), build["id"], top_k=3
        )
        assert "twenty days" in hits[0][0].content or "Leave" in hits[0][0].content
        assert hits[0][1] > 0.5
    assert FACT in text["sample.txt"]


def test_scanned_pdf_and_corrupt_pdf(client, index, tmp_path):
    scanned, corrupt = tmp_path / "scan.pdf", tmp_path / "broken.pdf"
    make_scanned_pdf(scanned)
    build, ids = index([scanned])
    assert build["status"] == "succeeded", build["documents"]
    assert "reception" in chunks_of(client, ids["scan.pdf"])[0]["content"].lower()

    corrupt.write_bytes(b"%PDF-1.7\nthis is not really a pdf")
    build, ids = index([corrupt])
    outcome = {d["document_id"]: d for d in build["documents"]}[ids["broken.pdf"]]
    assert build["status"] == "failed" and outcome["status"] == "failed"
    assert outcome["error_details"]


def test_largest_chunks_fit_the_model(client, index, tmp_path):
    long = tmp_path / "long.txt"
    long.write_text("The policy applies to all staff. " * 600)
    for strategy, parameters in (
        ("fixed", {"chunk_size": 1800, "chunk_overlap": 0}),
        ("fixed", {"chunk_size": 8000, "unit": "characters"}),
    ):
        build, _ = index(
            [long] if strategy == "fixed" and parameters["chunk_size"] == 1800 else [],
            {"chunking": {"strategy": strategy, "parameters": parameters}},
        )
        assert build["status"] == "succeeded", build["documents"]


def test_advanced_strategies_with_real_models(client, index, tmp_path):
    folder = tmp_path / "samples"
    folder.mkdir()
    paths = make_all(folder)
    _, ids = index([paths["pdf"], paths["pptx"], paths["xlsx"]])
    for strategy in ("layout", "parent_child", "semantic", "contextual_header", "proposition"):
        build, _ = index([], {"chunking": {"strategy": strategy}})
        assert build["status"] == "succeeded", (strategy, build["documents"])
        pdf = client.get(
            f"{API}/documents/{ids['sample.pdf']}/chunks", params={"index_build_id": build["id"]}
        ).json()["items"]
        assert "twenty days" in " ".join(c["content"] for c in pdf).lower(), strategy


def test_question_answered_with_citation_by_real_models(client, index, collection_id, tmp_path):
    leave, server = tmp_path / "leave.txt", tmp_path / "server.txt"
    leave.write_text(FACT)
    server.write_text("The server room must stay below 24 degrees.")
    _, ids = index([leave, server])

    def ask(question):
        body = {"collection_id": collection_id, "query": question}
        response = client.post(f"{API}/query", json=body)
        assert response.status_code == 200, response.text
        return response.json()

    answer = ask("How many days of paid annual leave do employees receive?")
    assert "20" in answer["answer"] or "twenty" in answer["answer"].lower()
    assert ids["leave.txt"] in {c["document_id"] for c in answer["citations"]}
    assert ask("What is the monthly parking fee?")["abstained"]


def test_real_cross_encoder_prefers_the_relevant_text():
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    scores = reranker.score(
        "How many days of paid annual leave do employees receive?",
        ["The server room must stay below 24 degrees.", FACT],
        batch_size=2,
    )
    assert scores[1] > scores[0] and reranker.revision()


def test_real_judge_grades_a_wrong_answer_lower():
    llm = OllamaChat("http://localhost:11434", 600)
    model = "qwen2.5:7b-instruct"
    question = "How many days of paid annual leave do employees receive?"

    def grade(answer):
        scores, _ = judge_answer(llm, model, question, answer, [FACT], FACT)
        return scores["correctness"]

    assert grade(FACT) > grade("Employees receive three days of paid leave.")
