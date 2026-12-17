"""Create, read, update and delete collections."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import Collection
from app.storage.local import LocalStorage


def _commit_unique_name(db: Session) -> None:
    """Commit, reporting a duplicate name as a conflict."""
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("A collection with this name already exists") from exc


def create(db: Session, name: str, description: str | None, meta: dict) -> Collection:
    """Create a collection."""
    collection = Collection(name=name, description=description, meta=meta)
    db.add(collection)
    _commit_unique_name(db)
    return collection


def get(db: Session, collection_id: uuid.UUID) -> Collection:
    """Return one collection, or raise NotFoundError."""
    collection = db.get(Collection, collection_id)
    if collection is None:
        raise NotFoundError("Collection not found")
    return collection


def list_page(db: Session, limit: int, offset: int) -> tuple[list[Collection], int]:
    """One page of collections and the total count."""
    total = db.scalar(select(func.count()).select_from(Collection)) or 0
    query = select(Collection).order_by(Collection.created_at, Collection.id)
    return list(db.scalars(query.limit(limit).offset(offset))), total


def update(db: Session, collection_id: uuid.UUID, changes: dict) -> Collection:
    """Change the given fields of a collection."""
    collection = get(db, collection_id)
    for field, value in changes.items():
        setattr(collection, field, value)
    _commit_unique_name(db)
    return collection


def delete(db: Session, storage: LocalStorage, collection_id: uuid.UUID) -> None:
    """Delete a collection with all its documents, builds and files."""
    db.delete(get(db, collection_id))  # documents and jobs cascade in the database
    db.commit()
    storage.delete_collection(collection_id)
