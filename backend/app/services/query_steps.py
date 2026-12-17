"""The steps of answering a question, in the order they run.

Each step records what it did in the trace. app/services/query_service.py calls
them one after another.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document, QueryRun
from app.ingestion.embeddings.base import EmbeddingModel
from app.providers.llm.base import ChatModel
from app.rag import citations, prompt
from app.rag.compression import compress
from app.rag.config import ContextSettings, GenerationSettings
from app.rag.context_builder import Context, build_context
from app.rag.expansion import evidence_options, join_chunks
from app.rag.reranking.cross_encoder import CrossEncoderReranker
from app.rag.reranking.rerank import rerank
from app.rag.retrieval.base import Candidate, SearchRequest
from app.rag.retrieval.multi import search_queries
from app.rag.trace import Trace
from app.rag.transformations import (
    TRANSFORM_PROMPT_VERSION,
    Ask,
    SearchQuery,
    without_duplicates,
)
from app.services.query_plan import QueryPlan, Step


def transform(llm: ChatModel, question: str, steps: list[Step], trace: Trace) -> list[SearchQuery]:
    """Apply the query transformations and return everything to search for."""
    queries = [SearchQuery(question)]
    for step in steps:
        with trace.stage("query_transformation") as details:
            model = step.params.model
            details.update(
                strategy=step.strategy.name,
                model=model,
                revision=llm.revision(model),
                prompt_version=TRANSFORM_PROMPT_VERSION,
            )

            ask = _asker(llm, step, trace, details)
            result = without_duplicates(step.strategy.transform(queries, step.params, ask))
            if result == queries:
                trace.warnings.append(f"{step.strategy.name} produced nothing new")
            queries = result
            details["queries"] = [{"origin": q.origin, "text": q.text} for q in queries]
    return queries


def _asker(llm: ChatModel, step: Step, trace: Trace, details: dict) -> Ask:
    """A function a transformation can call the model with, recording what it cost."""

    def ask(system: str, user: str) -> str:
        """Send one request and return the text of the answer."""
        reply = llm.generate(step.params.model, system, user, 0, step.params.max_output_tokens)
        trace.add_tokens(reply.input_tokens, reply.output_tokens)
        details.update(input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
        return reply.text

    return ask


def search(
    request: SearchRequest, queries: list[SearchQuery], plan: QueryPlan, trace: Trace
) -> tuple[list[Candidate], dict[int, str]]:
    """Retrieve, then rerank if asked to.

    Returns all candidates and {rank: reason} for those reranking dropped. With
    reranking, retrieval returns `candidate_k` chunks and the best `top_k` are kept.
    """
    params = plan.retrieval.params
    if plan.reranks:
        params = _widen(params, plan.reranking.params.candidate_k)

    strategy = plan.retrieval.strategy
    with trace.stage("retrieval") as details:
        candidates, extra = search_queries(request, queries, strategy.retrieve, params)
        details.update(strategy=strategy.name, retrieved=len(candidates), **extra)

    # Reranking is slow: do not keep a database transaction open meanwhile.
    request.db.commit()
    if not plan.reranks:
        return candidates, {}

    with trace.stage("reranking") as details:
        reranker = CrossEncoderReranker(plan.reranking.params.model)
        details.update(model=reranker.name, revision=reranker.revision())
        candidates, dropped = rerank(
            reranker,
            request.query,  # the original question
            candidates,
            plan.retrieval.params.top_k,
            plan.reranking.params,
        )
        details.update(scored=len(candidates), kept=len(candidates) - len(dropped))
    return candidates, dropped


def _widen(params, candidate_k: int):
    """Make retrieval return `candidate_k` chunks, so the reranker has a choice.

    Strategies that pick from a larger pool get a pool at least as large (twice
    as large for MMR, which would otherwise have nothing to choose between).
    """
    update = {"top_k": candidate_k}
    for name, factor in (("dense_candidates", 1), ("bm25_candidates", 1), ("candidate_k", 2)):
        if name in type(params).model_fields:
            update[name] = max(getattr(params, name), candidate_k * factor)
    return params.model_copy(update=update)


def assemble_context(
    db: Session,
    embedder: EmbeddingModel,
    question: str,
    candidates: list[Candidate],
    dropped: dict[int, str],
    settings: ContextSettings,
    trace: Trace,
) -> Context:
    """Expand, compress and fit the kept candidates into the token budget."""
    with trace.stage("context") as details:
        kept = [c for c in candidates if c.rank not in dropped]
        query_vector = embedder.embed_query(question) if settings.compress and kept else None

        def options(chunk):
            """The chunk, with its parent or neighbours if asked for."""
            return evidence_options(db, chunk, settings.expand_parent, settings.adjacent_chunks)

        def render(chunks):
            """The chunks as the text the model will read."""
            text = join_chunks(chunks)
            if query_vector is not None:
                text = compress(text, query_vector, embedder, settings.compress_keep)
            header = chunks[0].meta.get("context_prefix")
            return f"{header}\n{text}" if header else text

        context = build_context(
            kept, _document_names(db, kept), settings.max_context_tokens, options, render
        )
        details.update(
            sources=len(context.sources),
            tokens=context.token_count,
            excluded=len(context.excluded),
            expanded=sum(
                [chunk.id for chunk in s.chunks] != [s.candidate.chunk.id] for s in context.sources
            ),
            compressed=query_vector is not None,
        )
        context.excluded.update(dropped)
    return context


def generate_answer(
    llm: ChatModel, run: QueryRun, settings: GenerationSettings, context: Context, trace: Trace
) -> None:
    """Ask the model and fill in the answer and citations on the run."""
    if not context.sources:
        # With no evidence there is nothing to ask the model about.
        run.answer, run.abstained = prompt.ABSTAIN_ANSWER, True
        trace.warnings.append("No chunk was retrieved, so no answer was generated")
        return

    with trace.stage("generation") as details:
        run.chat_model_revision = llm.revision(settings.model)
        completion = llm.generate(
            settings.model,
            prompt.SYSTEM_PROMPT,
            prompt.user_prompt(run.query, context.sources),
            settings.temperature,
            settings.max_output_tokens,
        )
        trace.add_tokens(completion.input_tokens, completion.output_tokens)
        details.update(
            model=settings.model,
            prompt_version=prompt.PROMPT_VERSION,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            finish_reason=completion.finish_reason,
        )

    run.answer = completion.text
    run.finish_reason = completion.finish_reason
    run.abstained = citations.is_abstention(completion.text)
    if not run.abstained:
        with trace.stage("citations") as details:
            run.citations, warnings = citations.resolve_citations(completion.text, context.sources)
            trace.warnings += warnings
            details.update(cited=len(run.citations))
    if completion.finish_reason == "length":
        trace.warnings.append("The answer was cut off at max_output_tokens")


def _document_names(db: Session, candidates: list[Candidate]) -> dict[uuid.UUID, str]:
    """Filenames of the documents the candidates come from."""
    ids = {candidate.chunk.document_id for candidate in candidates}
    rows = db.execute(select(Document.id, Document.filename).where(Document.id.in_(ids)))
    return {document_id: filename for document_id, filename in rows}
