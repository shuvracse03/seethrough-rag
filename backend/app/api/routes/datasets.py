"""Evaluation dataset endpoints."""

import uuid

from fastapi import APIRouter, UploadFile

from app.api.dependencies import DbSession, Limit, Offset
from app.api.schemas import Page
from app.api.schemas_evaluation import (
    DatasetCreate,
    DatasetItemOut,
    DatasetOut,
    ItemsAdd,
    ItemsAdded,
    ValidateRequest,
    ValidationReport,
)
from app.core.exceptions import FileTooLargeError
from app.evaluation.importer import parse_file
from app.services import dataset_service

router = APIRouter(prefix="/datasets", tags=["datasets"])

MAX_IMPORT_BYTES = 5 * 1024 * 1024


def _out(db, dataset) -> DatasetOut:
    """A dataset with its number of questions."""
    result = DatasetOut.model_validate(dataset)
    result.item_count = dataset_service.item_count(db, dataset.id)
    return result


@router.post("", response_model=DatasetOut, status_code=201)
def create_dataset(body: DatasetCreate, db: DbSession):
    """Create an empty dataset."""
    return _out(db, dataset_service.create(db, body.name, body.description))


@router.get("", response_model=Page[DatasetOut])
def list_datasets(db: DbSession, limit: Limit = 50, offset: Offset = 0):
    """List datasets."""
    found, total = dataset_service.list_page(db, limit, offset)
    items = [_out(db, dataset) for dataset in found]
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: uuid.UUID, db: DbSession):
    """Dataset details."""
    return _out(db, dataset_service.get(db, dataset_id))


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: uuid.UUID, db: DbSession):
    """Delete a dataset that was never evaluated."""
    dataset_service.delete(db, dataset_id)


@router.post("/{dataset_id}/versions", response_model=DatasetOut, status_code=201)
def new_dataset_version(dataset_id: uuid.UUID, db: DbSession):
    """Copy the questions into a new version that can be edited."""
    return _out(db, dataset_service.copy_as_new_version(db, dataset_id))


@router.post("/{dataset_id}/items", response_model=ItemsAdded, status_code=201)
def add_items(dataset_id: uuid.UUID, body: ItemsAdd, db: DbSession):
    """Add questions with their ground truth."""
    total = dataset_service.add_items(db, dataset_id, body.items)
    return {"added": len(body.items), "item_count": total}


@router.post("/{dataset_id}/import", response_model=ItemsAdded, status_code=201)
def import_items(dataset_id: uuid.UUID, file: UploadFile, db: DbSession):
    """Add questions from a JSONL or CSV file."""
    content = file.file.read(MAX_IMPORT_BYTES + 1)
    if len(content) > MAX_IMPORT_BYTES:
        raise FileTooLargeError("The import file is larger than 5 MB")
    items = parse_file(file.filename or "", content)
    total = dataset_service.add_items(db, dataset_id, items)
    return {"added": len(items), "item_count": total}


@router.get("/{dataset_id}/items", response_model=list[DatasetItemOut])
def list_items(dataset_id: uuid.UUID, db: DbSession):
    """The questions of a dataset."""
    dataset_service.get(db, dataset_id)
    return dataset_service.items(db, dataset_id)


@router.delete("/{dataset_id}/items/{item_id}", status_code=204)
def delete_item(dataset_id: uuid.UUID, item_id: uuid.UUID, db: DbSession):
    """Remove a question from a dataset that was never evaluated."""
    dataset_service.delete_item(db, dataset_id, item_id)


@router.post("/{dataset_id}/validate", response_model=ValidationReport)
def validate_dataset(dataset_id: uuid.UUID, body: ValidateRequest, db: DbSession):
    """Check the ground truth against an index build before spending time evaluating."""
    return dataset_service.validate(db, dataset_id, body.collection_id, body.index_build_id)
