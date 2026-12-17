"""Every screen draws, with a stand-in for the backend."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from api_client import Api

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")

COLLECTION = {"id": "c1", "name": "HR"}
BUILD = {
    "id": "b1",
    "status": "succeeded",
    "is_active": True,
    "chunking_strategy": "recursive",
    "chunking_config": {"chunk_size": 512},
    "created_at": "2026-01-02T10:00:00",
    "error_details": None,
}
DOCUMENT = {
    "id": "d1",
    "filename": "leave [draft].md",
    "status": "indexed",
    "file_size": 300,
    "error_details": None,
}


@pytest.fixture
def backend(monkeypatch):
    """Answer the API calls from memory."""
    answers = {
        "collections": [COLLECTION],
        "documents": [DOCUMENT],
        "index_builds": [BUILD],
        "index_build": {"documents": [{"document_id": "d1", "chunk_count": 1, "warnings": []}]},
        "chunks": [{"chunk_index": 0, "content": "<b>Leave</b>", "token_count": 3, "metadata": {}}],
        "strategies": {
            "chunking": [{"name": "recursive", "description": "", "default": True, "defaults": {}}],
            "retrieval": [{"name": "dense"}, {"name": "hybrid"}],
        },
        "pipelines": [],
        "datasets": [],
        "experiments": [],
    }
    for name, answer in answers.items():
        monkeypatch.setattr(Api, name, lambda self, *args, _answer=answer: _answer)
    st.cache_resource.clear()
    return answers


@pytest.mark.parametrize("screen", ["Documents", "Playground", "Evaluation", "Glossary"])
def test_screen_draws(backend, screen):
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["keep_screen"] = screen
    app.session_state["document_id"] = "d1"
    app.run()
    assert not app.exception
    assert not app.error


def test_deleting_is_confirmed_first(backend, monkeypatch):
    deleted = []
    monkeypatch.setattr(Api, "delete_document", lambda self, i: deleted.append(i))
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.button(key="delete_d1").click().run()
    assert deleted == []
    next(b for b in app.button if b.label == "Delete document").click().run()
    assert deleted == ["d1"]


def test_an_unreachable_backend_is_explained(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "http://127.0.0.1:9")
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert "Cannot reach the backend" in app.error[0].value.replace("\\", "")
    st.cache_resource.clear()
