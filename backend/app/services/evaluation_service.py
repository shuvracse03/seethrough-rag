"""Run a pipeline against every question of a dataset and score the results.

An evaluation is created by the API and run by the worker. Each question is an
ordinary query run, so it can be inspected like any other. A restarted
evaluation continues where it stopped.
"""

import hashlib
import json
import logging
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import VERSION
from app.core.config import get_settings
from app.core.exceptions import AppError, ConflictError, InvalidConfigError, NotFoundError
from app.db.models import (
    DatasetItem,
    Document,
    Evaluation,
    EvaluationResult,
    IndexBuild,
    IndexBuildDocument,
    JobStatus,
    QueryRun,
)
from app.evaluation import metrics as measure
from app.evaluation.config import MAX_K, EvaluationConfig
from app.evaluation.judge import JUDGE_PROMPT_VERSION, judge_answer
from app.evaluation.summary import summarise
from app.ingestion.embeddings.base import EmbeddingModel
from app.providers.llm.base import ChatModel, LLMError
from app.rag.config import QuerySettings
from app.rag.reranking.rerank import LOW_RERANK_SCORE, NOT_IN_TOP_K
from app.services import dataset_service, job_service, query_service, run_service

logger = logging.getLogger(__name__)

# A judged score under this marks the question as needing a look.
LOW_SCORE = 0.5


def create(
    db: Session,
    *,
    label: str,
    collection_id: uuid.UUID,
    index_build_id: uuid.UUID | None,
    dataset_id: uuid.UUID,
    pipeline_config: dict,
    pipeline_id: uuid.UUID | None,
    config: EvaluationConfig,
    experiment_id: uuid.UUID | None = None,
) -> Evaluation:
    """Record an evaluation and its job. The caller commits and dispatches the job."""
    build = query_service.choose_build(db, collection_id, index_build_id)
    dataset = dataset_service.get(db, dataset_id, lock=True)
    questions = dataset_service.items(db, dataset.id)
    if not questions:
        raise ConflictError("The dataset has no questions")
    corpus = _corpus(db, build.id)
    _check_documents(db, build.id, questions)
    if config.judge.enabled:
        config.judge.model = config.judge.model or get_settings().chat_model
    dataset.locked = True

    evaluation = Evaluation(
        id=uuid.uuid4(),
        experiment_id=experiment_id,
        label=label,
        collection_id=collection_id,
        index_build_id=build.id,
        dataset_id=dataset.id,
        pipeline_id=pipeline_id,
        pipeline_config=pipeline_config,
        config=config.model_dump(),
        snapshot={
            "dataset_name": dataset.name,
            "dataset_version": dataset.version,
            "questions": len(questions),
            "corpus_hash": _hash(corpus),
            "documents": len(corpus),
            "chunking": {"strategy": build.chunking_strategy, "parameters": build.chunking_config},
            "embedding_model": build.embedding_model,
            "embedding_revision": build.embedding_revision,
            "pipeline_hash": _hash(pipeline_config),
            "judge_prompt_version": JUDGE_PROMPT_VERSION if config.judge.enabled else None,
            "app_version": VERSION,
        },
    )
    db.add(evaluation)
    db.flush()
    return evaluation


def run(db: Session, embedder: EmbeddingModel, llm: ChatModel, evaluation_id: uuid.UUID) -> None:
    """Answer and score every question not done yet, then summarise."""
    evaluation = db.get(Evaluation, evaluation_id)
    if evaluation is None:
        return
    evaluation.status, evaluation.error_details = JobStatus.RUNNING, None
    db.commit()

    config = EvaluationConfig.model_validate(evaluation.config)
    done = set(
        db.scalars(
            select(EvaluationResult.item_id).where(EvaluationResult.evaluation_id == evaluation_id)
        )
    )
    for item in dataset_service.items(db, evaluation.dataset_id):
        if item.id in done:
            continue
        result = _evaluate_item(db, embedder, llm, evaluation, config, item)
        if db.get(Evaluation, evaluation_id, populate_existing=True) is None:
            return  # the collection was deleted meanwhile
        db.add(result)
        db.commit()

    rows = results(db, evaluation_id)
    evaluation = db.get(Evaluation, evaluation_id, populate_existing=True)
    evaluation.summary = summarise(rows, config)
    evaluation.status = JobStatus.SUCCEEDED
    evaluation.finished_at = func.now()
    db.commit()


def _evaluate_item(
    db: Session,
    embedder: EmbeddingModel,
    llm: ChatModel,
    evaluation: Evaluation,
    config: EvaluationConfig,
    item,
) -> EvaluationResult:
    """Ask one question and score it. A failure is recorded, not raised."""
    result = EvaluationResult(
        evaluation_id=evaluation.id, item_id=item.id, metrics={}, metrics_by_k={}, failures=[]
    )
    try:
        query_run = query_service.answer_query(
            db,
            embedder,
            llm,
            evaluation.collection_id,
            evaluation.index_build_id,
            item.question,
            QuerySettings.model_validate(evaluation.pipeline_config),
        )
    except AppError as exc:
        db.rollback()
        run_id = exc.details.get("run_id")
        result.run_id = uuid.UUID(run_id) if run_id else None
        result.error, result.failures = exc.message, ["error"]
        if result.run_id and item.answerable:
            _score_search_of_failed_run(db, result, item, config.k)
        return result

    result.run_id = query_run.id
    retrieved = run_service.retrieval(db, query_run.id)
    result.metrics = _score(item, query_run, retrieved, config.k)
    if item.answerable:
        result.metrics_by_k = _scores_at_every_k(item, retrieved)

    sources = [r["context_text"] for r in retrieved if r["context_text"]]
    if config.judge.enabled and item.answerable and not query_run.abstained and sources:
        db.commit()  # the judge is slow: no transaction stays open
        try:
            scores, result.judge_reason = judge_answer(
                llm,
                config.judge.model,
                item.question,
                query_run.answer,
                sources,
                item.reference_answer,
            )
            result.metrics = {**result.metrics, **scores}
        except LLMError as exc:
            logger.warning("Judge failed for run %s: %s", query_run.id, exc)
            result.failures = ["judge failed"]

    result.failures = [*result.failures, *_failures(item, result.metrics)]
    return result


def _score_search_of_failed_run(db: Session, result: EvaluationResult, item, k: int) -> None:
    """Keep the retrieval scores when only a later step, usually the answer, failed.

    The search itself worked, so leaving the question out would shrink the
    comparison to the questions the language model happened to answer.
    """
    query_run = db.get(QueryRun, result.run_id)
    searched = any(
        stage["name"] == "context" and "error" not in stage["details"] for stage in query_run.stages
    )
    if searched:
        retrieved = run_service.retrieval(db, result.run_id)
        result.metrics = _retrieval_scores(item, retrieved, k)
        result.metrics_by_k = _scores_at_every_k(item, retrieved)


def _retrieval_scores(item, retrieved: list[dict], k: int) -> dict:
    """What can be said about the search and the context, without an answer."""
    documents, passages = item.relevant_documents, item.relevant_passages
    scores = measure.retrieval_metrics(_ranked(retrieved), documents, passages, k)
    if passages:
        texts = [r["context_text"] for r in retrieved if r["context_text"]]
        scores["context_recall"] = measure.context_recall(texts, passages)
    return scores


def _scores_at_every_k(item, retrieved: list[dict]) -> dict:
    """The retrieval metrics at each k, so the interface can change k later."""
    return measure.metrics_at_every_k(
        _ranked(retrieved), item.relevant_documents, item.relevant_passages, MAX_K
    )


def _score(item, query_run: QueryRun, retrieved: list[dict], k: int) -> dict:
    """All metrics that need no model."""
    scores = {"abstention_correct": float(query_run.abstained != item.answerable)}
    if not item.answerable:
        return scores

    documents, passages = item.relevant_documents, item.relevant_passages
    scores.update(_retrieval_scores(item, retrieved, k))
    if not query_run.abstained:
        scores["citation_coverage"] = measure.citation_coverage(query_run.answer)
        if documents or passages:
            numbers = {citation["number"] for citation in query_run.citations}
            cited = [
                _as_result(r, "context_text") for r in retrieved if r["source_number"] in numbers
            ]
            scores["citation_correctness"] = measure.citation_correctness(
                cited, documents, passages
            )
    return scores


def _ranked(retrieved: list[dict]) -> list[measure.Result]:
    """The chunks that count as retrieved, best first: reranking's rejects do not."""
    rejected = (NOT_IN_TOP_K, LOW_RERANK_SCORE)
    return [_as_result(r, "content") for r in retrieved if r["excluded_reason"] not in rejected]


def _as_result(retrieved: dict, text_field: str) -> measure.Result:
    """A retrieval row in the form the metrics take."""
    keys = {str(retrieved["document_id"]), retrieved["document_name"]}
    return measure.Result(keys, retrieved[text_field] or "")


def _failures(item, scores: dict) -> list[str]:
    """Why a question deserves a look, if it does."""
    reasons = []
    if scores.get("abstention_correct") == 0:
        reasons.append("should have answered" if item.answerable else "should have abstained")
    if 0 in (scores.get("doc_hit_rate"), scores.get("passage_hit_rate")):
        reasons.append("relevant text not retrieved")
    for name in ("faithfulness", "correctness"):
        if scores.get(name, 1) < LOW_SCORE:
            reasons.append(f"low {name}")
    return reasons


def get(db: Session, evaluation_id: uuid.UUID) -> Evaluation:
    """Return one evaluation, or raise NotFoundError."""
    evaluation = db.get(Evaluation, evaluation_id)
    if evaluation is None:
        raise NotFoundError("Evaluation not found")
    return evaluation


def completed_count(db: Session, evaluation_id: uuid.UUID) -> int:
    """How many questions are done, for showing progress."""
    query = select(func.count()).where(EvaluationResult.evaluation_id == evaluation_id)
    return db.scalar(query.select_from(EvaluationResult)) or 0


def results(db: Session, evaluation_id: uuid.UUID) -> list[dict]:
    """Per-question results with the answer and cost of each run."""
    get(db, evaluation_id)
    rows = db.execute(
        select(EvaluationResult, DatasetItem, QueryRun)
        .join(DatasetItem, DatasetItem.id == EvaluationResult.item_id)
        .outerjoin(QueryRun, QueryRun.id == EvaluationResult.run_id)
        .where(EvaluationResult.evaluation_id == evaluation_id)
        .order_by(DatasetItem.position)
    )
    return [
        {
            "item_id": str(item.id),
            "question": item.question,
            "reference_answer": item.reference_answer,
            "run_id": str(run.id) if run else None,
            "answer": run.answer if run else None,
            "abstained": run.abstained if run else False,
            "citations": run.citations if run else [],
            "latency_ms": run.latency_ms if run else 0,
            "input_tokens": run.input_tokens if run else 0,
            "output_tokens": run.output_tokens if run else 0,
            "stages": run.stages if run else [],
            "candidates": _candidate_count(run),
            "error": result.error,
            "metrics": result.metrics,
            "metrics_by_k": result.metrics_by_k,
            "failures": result.failures,
            "judge_reason": result.judge_reason,
        }
        for result, item, run in rows
    ]


def _candidate_count(run: QueryRun | None) -> int:
    """How many chunks retrieval returned in a run."""
    stages = run.stages if run else []
    return next((s["details"]["retrieved"] for s in stages if s["name"] == "retrieval"), 0)


def queue(db: Session, evaluations: list[Evaluation]) -> None:
    """Commit new evaluations and put their jobs on the queue."""
    jobs = [job_service.new_evaluation_job(db, evaluation) for evaluation in evaluations]
    db.commit()
    for job in jobs:
        job_service.dispatch(db, job)


def _corpus(db: Session, build_id: uuid.UUID) -> list[str]:
    """Checksums of the documents in a build: the same list means the same corpus."""
    query = select(IndexBuildDocument.checksum).where(IndexBuildDocument.index_build_id == build_id)
    return sorted(db.scalars(query))


def _check_documents(db: Session, build_id: uuid.UUID, questions: list) -> None:
    """Refuse ground truth naming documents the build lacks; it would score as a miss."""
    rows = db.execute(
        select(Document.id, Document.filename)
        .join(IndexBuildDocument, IndexBuildDocument.document_id == Document.id)
        .join(IndexBuild, IndexBuild.id == IndexBuildDocument.index_build_id)
        .where(IndexBuild.id == build_id)
    )
    known = {value for row in rows for value in (str(row.id), row.filename)}
    missing = sorted({d for q in questions for d in q.relevant_documents} - known)
    if missing:
        raise InvalidConfigError(
            "The dataset names documents that are not in this index build", missing=missing[:20]
        )


def _hash(value) -> str:
    """A short fingerprint of any JSON value."""
    encoded = json.dumps(value, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]
