"""Shared test setup: a test database, temporary storage, and fake queue and models."""

import hashlib
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from dotenv import dotenv_values
from sqlalchemy.engine import make_url

BACKEND_DIR = Path(__file__).resolve().parents[1]

# Tests wipe the database, so they only ever use TEST_DATABASE_URL, and only a *_test one.
_url = os.environ.get("TEST_DATABASE_URL") or dotenv_values(BACKEND_DIR / ".env").get(
    "TEST_DATABASE_URL"
)
if not _url or not (make_url(_url).database or "").endswith("_test"):
    raise pytest.UsageError("Set TEST_DATABASE_URL to a database whose name ends in _test")
os.environ["DATABASE_URL"] = _url

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.models import BackgroundJob  # noqa: E402
from app.db.session import get_engine, get_sessionmaker  # noqa: E402
from app.ingestion.embeddings.base import EmbeddingError  # noqa: E402
from app.ingestion.embeddings.factory import get_embedding_model  # noqa: E402
from app.main import app  # noqa: E402
from app.providers.llm.base import Completion  # noqa: E402
from app.providers.llm.ollama import OllamaChat  # noqa: E402
from app.rag.reranking.cross_encoder import CrossEncoderReranker  # noqa: E402
from app.services import ingestion_service, job_service  # noqa: E402
from app.storage.local import LocalStorage  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def schema():
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "app/db/migrations"))
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    yield
    get_engine().dispose()


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    with get_engine().begin() as connection:
        connection.execute(text("TRUNCATE collections, datasets, pipelines CASCADE"))
    monkeypatch.setattr(get_settings(), "storage_dir", tmp_path)


class FakeEmbedding:
    """Deterministic bag-of-words vectors: texts sharing words are close."""

    name = "fake-embed"
    dimensions = 768

    def __init__(self):
        self.fail = False

    def revision(self):
        return "fake-1"

    def embed_documents(self, texts):
        if self.fail:
            raise EmbeddingError("embedding service down")
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        vector = [0.001] * self.dimensions
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1
        return vector


class FakeChat:
    """Returns one statement per sentence of the passage."""

    def __init__(self):
        self.reply = lambda user: {"propositions": re.split(r"(?<=\.)\s+", user)}
        self.calls = []
        self.answer = "Employees receive twenty days of paid vacation. [1]"
        self.prompts = []  # (model, system, user) of every free-text request
        self.replies = {}  # part of a system prompt -> what to answer to it

    def generate(self, model, system, user, temperature, max_output_tokens):
        self.prompts.append((model, system, user))
        if isinstance(self.answer, Exception):
            raise self.answer
        text = next((r for part, r in self.replies.items() if part in system), self.answer)
        if isinstance(text, Exception):
            raise text
        return Completion(text, input_tokens=100, output_tokens=10, finish_reason="stop")

    def revision(self, model):
        return "fake-llm-1"

    def generate_json(self, model, system, user, schema):
        self.calls.append(user)
        return self.reply(user)


@pytest.fixture
def llm(monkeypatch):
    fake = FakeChat()
    monkeypatch.setattr(OllamaChat, "revision", lambda _, model: fake.revision(model))
    monkeypatch.setattr(OllamaChat, "generate_json", lambda _, *args: fake.generate_json(*args))
    monkeypatch.setattr(OllamaChat, "generate", lambda _, *args: fake.generate(*args))
    return fake


@pytest.fixture
def reranker(monkeypatch):
    """Replace the cross-encoder: texts mentioning `favourite` score highest."""
    fake = SimpleNamespace(favourite="server", calls=[])

    def score(self, query, texts, batch_size):
        fake.calls.append((self.name, query, texts))
        return [float(fake.favourite in text.lower()) for text in texts]

    monkeypatch.setattr(CrossEncoderReranker, "score", score)
    monkeypatch.setattr(CrossEncoderReranker, "revision", lambda self: "fake-rerank-1")
    return fake


@pytest.fixture
def embedder():
    fake = FakeEmbedding()
    app.dependency_overrides[get_embedding_model] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def queued(monkeypatch):
    """Replace the broker: record job ids instead of publishing them."""
    job_ids = []
    monkeypatch.setattr(job_service, "enqueue_ingestion", job_ids.append)
    monkeypatch.setattr(job_service, "enqueue_index_build", job_ids.append)
    monkeypatch.setattr(job_service, "enqueue_evaluation", job_ids.append)
    return job_ids


@pytest.fixture
def run_jobs(queued, embedder, llm):
    def run():
        while queued:
            job_id = queued.pop(0)
            with get_sessionmaker()() as db:
                storage = LocalStorage(get_settings().storage_dir)
                job = db.get(BackgroundJob, job_id)
                if job is not None and job.job_type == job_service.INDEX_JOB:
                    ingestion_service.build_index(
                        db, storage, embedder, OllamaChat("http://fake"), job_id
                    )
                elif job is not None and job.job_type == job_service.EVALUATION_JOB:
                    ingestion_service.evaluate(db, embedder, OllamaChat("http://fake"), job_id)
                else:
                    ingestion_service.process(db, storage, job_id)

    return run


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def collection_id(client):
    return client.post("/api/v1/collections", json={"name": "hr-policies"}).json()["id"]


LEAVE = "Employees receive twenty days of paid vacation every year."
SERVER = "The cooling system keeps the server room cold."
API = "/api/v1"


@pytest.fixture
def indexed(client, collection_id, run_jobs):
    """Two one-chunk documents and a successful index build over them."""
    documents = {}
    for name, content in (("leave.txt", LEAVE), ("server.txt", SERVER)):
        response = client.post(
            f"{API}/collections/{collection_id}/documents", files={"file": (name, content.encode())}
        )
        documents[name] = response.json()["document_id"]
    created = client.post(f"{API}/collections/{collection_id}/index-builds").json()
    run_jobs()
    return {"documents": documents, "build": created["index_build_id"]}


@pytest.fixture
def ask(client, collection_id):
    """Send a question; extra keyword arguments go into the request body."""

    def send(query="How many vacation days do employees receive?", **body):
        return client.post(
            f"{API}/query", json={"collection_id": collection_id, "query": query, **body}
        )

    return send
