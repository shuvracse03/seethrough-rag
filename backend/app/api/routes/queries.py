"""Asking questions."""

from fastapi import APIRouter

from app.api.dependencies import Chat, DbSession, Embedder
from app.api.schemas import QueryRequest, QueryResponse
from app.rag.config import QuerySettings
from app.services import query_service, run_service

router = APIRouter(tags=["queries"])


@router.post("/query", response_model=QueryResponse)
def ask(body: QueryRequest, db: DbSession, embedder: Embedder, llm: Chat):
    """Answer a question from a collection, with citations.

    With `debug`, the retrieved chunks and the stage timings are included.
    """
    query_settings = QuerySettings(
        query_transformations=body.query_transformations,
        retrieval=body.retrieval,
        reranking=body.reranking,
        context=body.context,
        generation=body.generation,
    )
    run = query_service.answer_query(
        db,
        embedder,
        llm,
        body.collection_id,
        body.index_build_id,
        body.query,
        query_settings,
    )
    response = {
        "run_id": run.id,
        "index_build_id": run.index_build_id,
        "answer": run.answer,
        "abstained": run.abstained,
        "citations": run.citations,
        "warnings": run.warnings,
        "metrics": {
            "latency_ms": run.latency_ms,
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
        },
        "trace_url": f"/api/v1/runs/{run.id}/trace",
    }
    if body.debug:
        response["retrieval"] = run_service.retrieval(db, run.id)
        response["stages"] = run.stages
    return response
