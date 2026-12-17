"""Experiments: several pipelines on the same questions, compared."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import Evaluation, Experiment, JobStatus
from app.evaluation.comparison import compare as compare_variants
from app.evaluation.config import EvaluationConfig
from app.services import (
    collection_service,
    dataset_service,
    evaluation_service,
    pipeline_service,
    query_service,
)


def create(
    db: Session,
    name: str,
    collection_id: uuid.UUID,
    dataset_id: uuid.UUID,
    variants: list[dict],
    config: EvaluationConfig,
    allow_different_corpus: bool,
) -> Experiment:
    """Save the definition of an experiment, checking that everything it names exists."""
    collection_service.get(db, collection_id)
    dataset_service.get(db, dataset_id)
    for variant in variants:
        pipeline_service.get(db, variant["pipeline_id"])
        build = query_service.choose_build(db, collection_id, variant["index_build_id"])
        # Pin the build now, so that a later run uses the same one.
        variant["index_build_id"] = str(build.id)
        variant["pipeline_id"] = str(variant["pipeline_id"])
    experiment = Experiment(
        name=name,
        collection_id=collection_id,
        dataset_id=dataset_id,
        variants=variants,
        config=config.model_dump(),
        allow_different_corpus=allow_different_corpus,
    )
    db.add(experiment)
    db.commit()
    return experiment


def start(db: Session, experiment_id: uuid.UUID) -> list[Evaluation]:
    """Create and queue one evaluation per variant."""
    experiment = get(db, experiment_id, lock=True)
    running = select(Evaluation.id).where(
        Evaluation.experiment_id == experiment.id,
        Evaluation.status.in_((JobStatus.QUEUED, JobStatus.RUNNING)),
    )
    if db.scalar(running.limit(1)):
        raise ConflictError("This experiment is already running")

    evaluations = []
    for variant in experiment.variants:
        pipeline = pipeline_service.get(db, uuid.UUID(variant["pipeline_id"]))
        evaluations.append(
            evaluation_service.create(
                db,
                label=variant["label"],
                collection_id=experiment.collection_id,
                index_build_id=uuid.UUID(variant["index_build_id"]),
                dataset_id=experiment.dataset_id,
                pipeline_config=pipeline.config,
                pipeline_id=pipeline.id,
                config=EvaluationConfig.model_validate(experiment.config),
                experiment_id=experiment.id,
            )
        )
    hashes = {e.snapshot["corpus_hash"] for e in evaluations}
    if len(hashes) > 1 and not experiment.allow_different_corpus:
        raise ConflictError("The index builds contain different documents")
    evaluation_service.queue(db, evaluations)
    return evaluations


def get(db: Session, experiment_id: uuid.UUID, lock: bool = False) -> Experiment:
    """Return one experiment, or raise NotFoundError."""
    experiment = db.get(Experiment, experiment_id, with_for_update=lock)
    if experiment is None:
        raise NotFoundError("Experiment not found")
    return experiment


def list_page(db: Session, limit: int, offset: int) -> tuple[list[Experiment], int]:
    """One page of experiments, newest first, and the total count."""
    total = db.scalar(select(func.count(Experiment.id))) or 0
    query = select(Experiment).order_by(Experiment.created_at.desc(), Experiment.id)
    return list(db.scalars(query.limit(limit).offset(offset))), total


def latest_evaluations(db: Session, experiment: Experiment) -> list[Evaluation]:
    """The newest evaluation of each variant, in the order of the variants."""
    query = (
        select(Evaluation)
        .where(Evaluation.experiment_id == experiment.id)
        .order_by(Evaluation.created_at)
    )
    newest = {evaluation.label: evaluation for evaluation in db.scalars(query)}
    return [newest[v["label"]] for v in experiment.variants if v["label"] in newest]


def results(db: Session, experiment_id: uuid.UUID) -> dict:
    """The comparison of the experiment's latest run."""
    experiment = get(db, experiment_id)
    evaluations = latest_evaluations(db, experiment)
    if not evaluations:
        raise ConflictError("The experiment has not been run yet")
    return compare(db, [e.id for e in evaluations], experiment.allow_different_corpus)


def compare(db: Session, evaluation_ids: list[uuid.UUID], allow_different_corpus: bool) -> dict:
    """Compare finished evaluations of one dataset; the first is the baseline."""
    evaluations = [evaluation_service.get(db, i) for i in evaluation_ids]
    unfinished = [e.label for e in evaluations if e.status != JobStatus.SUCCEEDED]
    if unfinished:
        raise ConflictError("Some evaluations have not finished", unfinished=unfinished)
    if len({e.dataset_id for e in evaluations}) > 1:
        raise ConflictError("The evaluations used different datasets")

    warnings = []
    if len({e.snapshot["corpus_hash"] for e in evaluations}) > 1:
        if not allow_different_corpus:
            raise ConflictError("The evaluations used different documents")
        warnings.append("The evaluations used different documents; compare with care")
    if len({e.config["k"] for e in evaluations}) > 1:
        warnings.append("The evaluations used different values of k")

    labels = [e.label for e in evaluations]
    variants = [
        {
            # Two evaluations may share a label; keep their columns apart.
            "label": e.label if labels.count(e.label) == 1 else f"{e.label} ({str(e.id)[:8]})",
            "evaluation_id": str(e.id),
            "config": {"pipeline": e.pipeline_config, **e.snapshot},
            "summary": e.summary,
            "results": evaluation_service.results(db, e.id),
        }
        for e in evaluations
    ]
    return {**compare_variants(variants), "warnings": warnings}
