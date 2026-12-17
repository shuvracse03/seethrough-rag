"""Answer one question and record how the answer was produced.

The steps are: transform the query, retrieve, rerank, build the context and
generate (see query_steps.py). Each is timed, and the run is saved even if a
model fails, so that failures can be inspected too.
"""

import logging
import time
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app import VERSION
from app.core.exceptions import ConflictError, NotFoundError, UpstreamError
from app.db.models import (
    Chunk,
    Collection,
    IndexBuild,
    JobStatus,
    QueryRun,
    RetrievalResult,
)
from app.ingestion import tokenizer
from app.ingestion.embeddings.base import EmbeddingError, EmbeddingModel
from app.providers.llm.base import ChatModel, LLMError
from app.rag import prompt
from app.rag.config import QuerySettings
from app.rag.context_builder import Context
from app.rag.reranking.base import RerankError
from app.rag.retrieval.base import Candidate, SearchRequest
from app.rag.trace import Trace
from app.services import collection_service, query_steps
from app.services.query_plan import plan_query

logger = logging.getLogger(__name__)

# The embedding model cannot read a longer question.
MAX_QUERY_TOKENS = 1800


def answer_query(
    db: Session,
    embedder: EmbeddingModel,
    llm: ChatModel,
    collection_id: uuid.UUID,
    index_build_id: uuid.UUID | None,
    question: str,
    settings: QuerySettings,
) -> QueryRun:
    """Run the whole pipeline for one question and return the saved run."""
    if tokenizer.count_tokens(question) > MAX_QUERY_TOKENS:
        raise ConflictError(f"The question is longer than {MAX_QUERY_TOKENS} tokens")
    plan = plan_query(settings)
    collection_service.get(db, collection_id)
    build = choose_build(db, collection_id, index_build_id)

    run = QueryRun(
        id=uuid.uuid4(),
        collection_id=collection_id,
        index_build_id=build.id,
        query=question,
        status=JobStatus.RUNNING,
        config={**settings.model_dump(), **plan.config()},
        chat_model=settings.generation.model,
        prompt_version=prompt.PROMPT_VERSION,
        embedding_model=build.embedding_model,
        embedding_revision=build.embedding_revision,
        app_version=VERSION,
        abstained=False,
        citations=[],
        warnings=[],
    )
    if plan.retrieval.strategy.uses_embeddings:
        _check_embedding_model(embedder, build)
    db.commit()  # model calls can take minutes: no transaction stays open for them

    trace = Trace()
    candidates: list[Candidate] = []
    context = Context()
    started = time.perf_counter()
    try:
        queries = query_steps.transform(llm, question, plan.transformations, trace)
        request = SearchRequest(db, embedder, build.id, question)
        candidates, dropped = query_steps.search(request, queries, plan, trace)
        context = query_steps.assemble_context(
            db, embedder, question, candidates, dropped, settings.context, trace
        )
        db.commit()
        query_steps.generate_answer(llm, run, settings.generation, context, trace)
        run.status = JobStatus.SUCCEEDED
    except (EmbeddingError, LLMError, RerankError) as exc:
        logger.warning("Query run %s failed: %s", run.id, exc)
        run.status = JobStatus.FAILED
        run.error_details = str(exc)

    run.stages = trace.stages
    run.warnings = trace.warnings
    run.input_tokens = trace.input_tokens
    run.output_tokens = trace.output_tokens
    run.latency_ms = round((time.perf_counter() - started) * 1000)
    _save(db, run, candidates, context)
    if run.status == JobStatus.FAILED:
        raise UpstreamError(run.error_details, run_id=str(run.id))
    return run


def choose_build(
    db: Session, collection_id: uuid.UUID, index_build_id: uuid.UUID | None
) -> IndexBuild:
    """The requested build, else the active one, else the newest successful one."""
    if index_build_id:
        build = db.get(IndexBuild, index_build_id)
        if build is None or build.collection_id != collection_id:
            raise NotFoundError("Index build not found in this collection")
        if build.status != JobStatus.SUCCEEDED:
            raise ConflictError("This index build has not succeeded", status=build.status.value)
        return build

    build = db.scalar(
        select(IndexBuild)
        .where(
            IndexBuild.collection_id == collection_id,
            IndexBuild.status == JobStatus.SUCCEEDED,
        )
        .order_by(IndexBuild.is_active.desc(), IndexBuild.created_at.desc())
        .limit(1)
    )
    if build is None:
        raise ConflictError("The collection has no successful index build yet")
    return build


def _check_embedding_model(embedder: EmbeddingModel, build: IndexBuild) -> None:
    """A question must be embedded by the same model version as the chunks."""
    if embedder.name != build.embedding_model:
        raise ConflictError(
            f"This build used {build.embedding_model}, but {embedder.name} is configured"
        )
    try:
        revision = embedder.revision()
    except EmbeddingError as exc:
        raise UpstreamError(str(exc)) from exc
    if revision != build.embedding_revision:
        raise ConflictError("The embedding model has changed; create a new index build")


def _save(db: Session, run: QueryRun, candidates: list[Candidate], context: Context) -> None:
    """Store the run and one row per retrieved chunk.

    Documents may have been deleted while the model was answering, so chunk
    references are checked (and locked) first.
    """
    if db.get(Collection, run.collection_id, with_for_update={"read": True}) is None:
        raise NotFoundError("The collection was deleted while the question was being answered")
    wanted = [candidate.chunk.id for candidate in candidates]
    still_there = set(
        db.scalars(select(Chunk.id).where(Chunk.id.in_(wanted)).with_for_update(read=True))
    )
    sources = {source.candidate.rank: source for source in context.sources}

    db.add(run)
    db.flush()
    for candidate in candidates:
        source = sources.get(candidate.rank)
        exists = candidate.chunk.id in still_there
        row = RetrievalResult(
            run_id=run.id,
            rank=candidate.rank,
            chunk_id=candidate.chunk.id if exists else None,
            score=candidate.score,
            scores=candidate.scores,
            excluded_reason=context.excluded.get(candidate.rank),
        )
        if source:
            row.source_number = source.number
            row.context_chunk_ids = [str(chunk.id) for chunk in source.chunks]
            # Text of a document deleted meanwhile must not be kept.
            row.context_text = source.text if exists else None
        db.add(row)
    db.commit()
