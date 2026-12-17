"""Evaluation datasets and their questions."""

import uuid

from sqlalchemy import delete as sql_delete
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import Chunk, Dataset, DatasetItem, Document, Evaluation, Experiment
from app.evaluation.importer import DatasetItemIn
from app.evaluation.metrics import passages_in
from app.services import query_service

MAX_ITEMS = 1000


def create(db: Session, name: str, description: str | None) -> Dataset:
    """Create an empty dataset."""
    dataset = Dataset(name=name, description=description)
    db.add(dataset)
    _commit_unique(db)
    return dataset


def get(db: Session, dataset_id: uuid.UUID, lock: bool = False) -> Dataset:
    """Return one dataset, or raise NotFoundError. `lock` holds the row until commit."""
    dataset = db.get(Dataset, dataset_id, with_for_update=lock, populate_existing=lock)
    if dataset is None:
        raise NotFoundError("Dataset not found")
    return dataset


def list_page(db: Session, limit: int, offset: int) -> tuple[list[Dataset], int]:
    """One page of datasets and the total count."""
    total = db.scalar(select(func.count(Dataset.id))) or 0
    query = select(Dataset).order_by(Dataset.name, Dataset.version)
    return list(db.scalars(query.limit(limit).offset(offset))), total


def item_count(db: Session, dataset_id: uuid.UUID) -> int:
    """Number of questions in a dataset."""
    query = select(func.count(DatasetItem.id)).where(DatasetItem.dataset_id == dataset_id)
    return db.scalar(query) or 0


def items(db: Session, dataset_id: uuid.UUID) -> list[DatasetItem]:
    """All questions of a dataset, in the order they were added."""
    query = select(DatasetItem).where(DatasetItem.dataset_id == dataset_id)
    return list(db.scalars(query.order_by(DatasetItem.position)))


def add_items(db: Session, dataset_id: uuid.UUID, new: list[DatasetItemIn]) -> int:
    """Append questions and return how many the dataset now has."""
    dataset = _editable(db, dataset_id)
    query = select(func.max(DatasetItem.position)).where(DatasetItem.dataset_id == dataset.id)
    last = db.scalar(query)
    start = 0 if last is None else last + 1
    total = item_count(db, dataset.id) + len(new)
    if total > MAX_ITEMS:
        raise ConflictError(f"A dataset holds at most {MAX_ITEMS} questions")
    for position, item in enumerate(new, start=start):
        values = item.model_dump()
        values["meta"] = values.pop("metadata")
        db.add(DatasetItem(dataset_id=dataset.id, position=position, **values))
    db.commit()
    return total


def delete_item(db: Session, dataset_id: uuid.UUID, item_id: uuid.UUID) -> None:
    """Remove one question from an unlocked dataset."""
    _editable(db, dataset_id)
    item = db.get(DatasetItem, item_id)
    if item is None or item.dataset_id != dataset_id:
        raise NotFoundError("Question not found")
    db.delete(item)
    db.commit()


def copy_as_new_version(db: Session, dataset_id: uuid.UUID) -> Dataset:
    """An editable copy with the next version number."""
    old = get(db, dataset_id)
    latest = db.scalar(select(func.max(Dataset.version)).where(Dataset.name == old.name))
    new = Dataset(name=old.name, version=latest + 1, description=old.description)
    db.add(new)
    _commit_unique(db)
    for item in items(db, old.id):
        values = {c: getattr(item, c) for c in _ITEM_COLUMNS}
        db.add(DatasetItem(dataset_id=new.id, **values))
    db.commit()
    return new


_ITEM_COLUMNS = (
    "position",
    "question",
    "reference_answer",
    "relevant_documents",
    "relevant_passages",
    "answerable",
    "question_type",
    "difficulty",
    "meta",
)


def delete(db: Session, dataset_id: uuid.UUID) -> None:
    """Delete a dataset that no evaluation or experiment refers to."""
    dataset = get(db, dataset_id, lock=True)
    for model in (Evaluation, Experiment):
        if db.scalar(select(model.id).where(model.dataset_id == dataset.id).limit(1)):
            raise ConflictError("The dataset is used by an evaluation or experiment")
    db.execute(sql_delete(DatasetItem).where(DatasetItem.dataset_id == dataset.id))
    db.delete(dataset)
    db.commit()


def validate(
    db: Session,
    dataset_id: uuid.UUID,
    collection_id: uuid.UUID,
    index_build_id: uuid.UUID | None,
) -> dict:
    """Check the ground truth against an index build.

    Reports documents the build does not contain, passages that no single chunk
    holds (wrong text, or cut in two by the chunker), and weak questions.
    """
    get(db, dataset_id)
    build = query_service.choose_build(db, collection_id, index_build_id)
    rows = db.execute(
        select(Chunk.content, Document.id, Document.filename)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.index_build_id == build.id)
    ).all()
    known = {str(row.id) for row in rows} | {row.filename for row in rows}

    errors, warnings = [], []
    questions = items(db, dataset_id)
    if not questions:
        errors.append("The dataset has no questions")
    for item in questions:
        name = f"Question {item.position + 1}"
        for document in item.relevant_documents:
            if document not in known:
                errors.append(f"{name}: document '{document}' is not in this index build")
        for passage in item.relevant_passages:
            if not any(passages_in(row.content, [passage]) for row in rows):
                warnings.append(f"{name}: no chunk contains the passage '{passage[:60]}'")
        if item.answerable and not (item.relevant_documents or item.relevant_passages):
            warnings.append(f"{name}: no relevant documents or passages, retrieval not measured")
    return {
        "index_build_id": build.id,
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
    }


def _editable(db: Session, dataset_id: uuid.UUID) -> Dataset:
    """The dataset, locked for writing; refused once an evaluation has used it."""
    dataset = get(db, dataset_id, lock=True)
    if dataset.locked:
        raise ConflictError("This dataset version has been evaluated; create a new version")
    return dataset


def _commit_unique(db: Session) -> None:
    """Commit, reporting a duplicate name and version as a conflict."""
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("A dataset with this name and version already exists") from exc
