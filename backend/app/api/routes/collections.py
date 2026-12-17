"""Collection endpoints."""

import uuid

from fastapi import APIRouter, Response

from app.api.dependencies import DbSession, Limit, Offset, Storage
from app.api.schemas import CollectionCreate, CollectionOut, CollectionUpdate, Page
from app.services import collection_service

router = APIRouter(prefix="/collections", tags=["collections"])


@router.post("", status_code=201, response_model=CollectionOut)
def create_collection(body: CollectionCreate, db: DbSession):
    """Create a collection."""
    return collection_service.create(db, body.name, body.description, body.metadata)


@router.get("", response_model=Page[CollectionOut])
def list_collections(db: DbSession, limit: Limit = 50, offset: Offset = 0):
    """List collections."""
    items, total = collection_service.list_page(db, limit, offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{collection_id}", response_model=CollectionOut)
def get_collection(collection_id: uuid.UUID, db: DbSession):
    """Collection details."""
    return collection_service.get(db, collection_id)


@router.patch("/{collection_id}", response_model=CollectionOut)
def update_collection(collection_id: uuid.UUID, body: CollectionUpdate, db: DbSession):
    """Update a collection."""
    changes = body.model_dump(exclude_unset=True)
    if "metadata" in changes:
        changes["meta"] = changes.pop("metadata")
    return collection_service.update(db, collection_id, changes)


@router.delete("/{collection_id}", status_code=204)
def delete_collection(collection_id: uuid.UUID, db: DbSession, storage: Storage):
    """Delete a collection and everything in it."""
    collection_service.delete(db, storage, collection_id)
    return Response(status_code=204)
