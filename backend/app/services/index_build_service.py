"""Index builds: one chunking configuration applied to all documents of a collection.

Two halves:
- API side: create, read, list, statistics and activation.
- Worker side: `run()` parses, chunks, embeds and stores every document.
"""

import hashlib
import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import AppError, ConflictError, NotFoundError
from app.db.models import (
    CHUNK_ROLE,
    BackgroundJob,
    Chunk,
    Document,
    DocumentStatus,
    IndexBuild,
    IndexBuildDocument,
    JobStatus,
    ParsedDocumentCache,
)
from app.ingestion.chunkers import registry
from app.ingestion.chunkers.base import Chunk as ChunkDraft  # not yet saved
from app.ingestion.chunkers.base import ChunkContext
from app.ingestion.embeddings.base import EmbeddingError, EmbeddingModel
from app.ingestion.indexers.pgvector import PgVectorStore, VectorRecord
from app.ingestion.models import ParsedDocument
from app.ingestion.parsers.base import ParseError
from app.ingestion.parsers.registry import parser_for
from app.providers.llm.base import ChatModel, LLMError
from app.services import collection_service, job_service
from app.storage.local import LocalStorage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# API side
# ---------------------------------------------------------------------------


def create(
    db: Session,
    collection_id: uuid.UUID,
    strategy: str | None,
    parameters: dict | None,
    embedder: EmbeddingModel,
) -> tuple[IndexBuild, BackgroundJob]:
    """Record a new build with a snapshot of the documents, and queue its job."""
    collection_service.get(db, collection_id)
    strategy_name, config = registry.resolve(strategy, parameters)
    documents = db.execute(
        select(Document.id, Document.checksum).where(
            Document.collection_id == collection_id, Document.status != DocumentStatus.DELETED
        )
    ).all()
    if not documents:
        raise ConflictError("The collection has no documents to index")

    build = IndexBuild(
        id=uuid.uuid4(),
        collection_id=collection_id,
        chunking_strategy=strategy_name,
        chunking_config=config,
        embedding_model=embedder.name,
        embedding_dimensions=embedder.dimensions,
    )
    db.add(build)
    db.flush()
    db.add_all(
        IndexBuildDocument(index_build_id=build.id, document_id=d.id, checksum=d.checksum)
        for d in documents
    )
    job = job_service.new_index_job(db, build)
    db.commit()
    job_service.dispatch(db, job)
    db.refresh(build)
    return build, job


def get(db: Session, build_id: uuid.UUID) -> IndexBuild:
    """Return one build, or raise NotFoundError."""
    build = db.get(IndexBuild, build_id)
    if build is None:
        raise NotFoundError("Index build not found")
    return build


def documents_of(db: Session, build_id: uuid.UUID) -> list[IndexBuildDocument]:
    """The documents a build covers, with the outcome of each."""
    query = (
        select(IndexBuildDocument)
        .where(IndexBuildDocument.index_build_id == build_id)
        .order_by(IndexBuildDocument.document_id)
    )
    return list(db.scalars(query))


def list_page(
    db: Session, collection_id: uuid.UUID, limit: int, offset: int
) -> tuple[list[IndexBuild], int]:
    """One page of a collection's builds, newest first, and the total count."""
    collection_service.get(db, collection_id)
    query = select(IndexBuild).where(IndexBuild.collection_id == collection_id)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    query = query.order_by(IndexBuild.created_at.desc(), IndexBuild.id)
    return list(db.scalars(query.limit(limit).offset(offset))), total


def stats(db: Session, build_id: uuid.UUID) -> dict:
    """Chunk counts and sizes. Sizes cover searchable chunks; parents are counted apart."""
    build = get(db, build_id)
    count, documents, total_tokens, smallest, largest, average = db.execute(
        select(
            func.count(Chunk.id),
            func.count(func.distinct(Chunk.document_id)),
            func.coalesce(func.sum(Chunk.token_count), 0),
            func.min(Chunk.token_count),
            func.max(Chunk.token_count),
            func.avg(Chunk.token_count),
        ).where(Chunk.index_build_id == build_id, CHUNK_ROLE != "parent")
    ).one()
    parent_count = db.scalar(
        select(func.count(Chunk.id)).where(Chunk.index_build_id == build_id, CHUNK_ROLE == "parent")
    )
    return {
        "index_build_id": build.id,
        "chunk_count": count,
        "parent_count": parent_count,
        "document_count": documents,
        "total_tokens": total_tokens,
        "min_tokens": smallest,
        "max_tokens": largest,
        "average_tokens": round(float(average), 1) if average is not None else None,
        "embedding_model": build.embedding_model,
        "embedding_revision": build.embedding_revision,
        "embedding_dimensions": build.embedding_dimensions,
        "distance_metric": build.distance_metric,
    }


def activate(db: Session, build_id: uuid.UUID) -> IndexBuild:
    """Make this build the collection's default. Only one build can be active."""
    build = get(db, build_id)
    if build.status != JobStatus.SUCCEEDED:
        raise ConflictError("Only a succeeded index build can be activated")
    try:
        db.execute(
            update(IndexBuild)
            .where(IndexBuild.collection_id == build.collection_id, IndexBuild.is_active)
            .values(is_active=False)
        )
        build.is_active = True
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Another build was activated at the same time; try again") from exc
    return build


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------


@dataclass
class Services:
    """The outside systems a build needs."""

    storage: LocalStorage
    embedder: EmbeddingModel
    llm: ChatModel


def run(db: Session, services: Services, build_id: uuid.UUID) -> str | None:
    """Execute a build from scratch. Returns an error message if it failed.

    A build succeeds only if every document in its snapshot is indexed, so that
    experiments never compare silently different sets of documents.
    """
    build = db.get(IndexBuild, build_id, populate_existing=True)
    build.status = JobStatus.RUNNING
    build.error_details = None
    db.execute(delete(Chunk).where(Chunk.index_build_id == build_id))  # leftovers of a retry
    db.commit()

    try:
        build.embedding_revision = services.embedder.revision()
        db.commit()
    except EmbeddingError as exc:
        return finish(db, build_id, str(exc))

    failures = 0
    for document_id in [d.document_id for d in documents_of(db, build_id)]:
        succeeded = _try_index_document(db, services, build, document_id)
        if succeeded is None:  # the collection was deleted while we were working
            return None
        if not succeeded:
            failures += 1

    error = f"{failures} document(s) failed; see the build's documents" if failures else None
    return finish(db, build_id, error)


def finish(db: Session, build_id: uuid.UUID, error: str | None) -> str | None:
    """Set the build's final status. A failed build keeps no chunks."""
    build = db.get(IndexBuild, build_id, with_for_update=True, populate_existing=True)
    if build is None:
        db.rollback()
        return None
    if error:
        _discard_results(db, build_id)
    build.status = JobStatus.FAILED if error else JobStatus.SUCCEEDED
    build.error_details = error
    db.commit()
    return error


def _discard_results(db: Session, build_id: uuid.UUID) -> None:
    """Remove a failed build's chunks, so that no partial index exists."""
    db.execute(delete(Chunk).where(Chunk.index_build_id == build_id))
    db.execute(
        update(IndexBuildDocument)
        .where(IndexBuildDocument.index_build_id == build_id)
        .values(chunk_count=0)
    )
    # Documents that only this build had indexed are not "indexed" any more.
    covered = select(IndexBuildDocument.document_id).where(
        IndexBuildDocument.index_build_id == build_id
    )
    has_chunks = select(Chunk.id).where(Chunk.document_id == Document.id).exists()
    db.execute(
        update(Document)
        .where(Document.status == DocumentStatus.INDEXED, Document.id.in_(covered), ~has_chunks)
        .values(status=DocumentStatus.UPLOADED, updated_at=func.now())
    )


def _try_index_document(
    db: Session, services: Services, build: IndexBuild, document_id: uuid.UUID
) -> bool | None:
    """Index one document and record the outcome.

    Returns True on success, False on failure, None if the build no longer exists.
    """
    key = (build.id, document_id)
    item = db.get(IndexBuildDocument, key, populate_existing=True)
    if item is None:
        return None
    item.status, item.error_details, item.chunk_count = JobStatus.RUNNING, None, 0
    db.commit()

    try:
        _index_document(db, services, build, item)
        return True
    except (ParseError, EmbeddingError, LLMError, AppError) as exc:
        message = str(exc)
    except FileNotFoundError:
        message = "Stored file is missing"
    except Exception:
        logger.exception("Indexing document %s failed", document_id)
        message = "Unexpected error; see the worker log"

    db.rollback()
    item = db.get(IndexBuildDocument, key, populate_existing=True)
    if item is None:
        return None
    item.status, item.error_details = JobStatus.FAILED, message
    db.commit()
    _set_document_status(db, document_id, DocumentStatus.FAILED, error_details=message)
    return False


def _index_document(
    db: Session, services: Services, build: IndexBuild, item: IndexBuildDocument
) -> None:
    """The pipeline for one document: parse, chunk, embed, store."""
    document = db.get(Document, item.document_id, populate_existing=True)
    if document.status == DocumentStatus.DELETED:
        raise ParseError("Document was deleted before indexing")

    # 1. Parse
    _set_document_status(db, document.id, DocumentStatus.PARSING, error_details=None)
    parsed = _parse(db, services.storage, document)

    # 2. Chunk
    _set_document_status(db, document.id, DocumentStatus.CHUNKING)
    context = ChunkContext(filename=document.filename, embedder=services.embedder, llm=services.llm)
    drafts = registry.chunk_document(
        parsed, build.chunking_strategy, build.chunking_config, context
    )
    if not drafts:
        raise ParseError("Chunking produced no chunks")

    # 3. Embed (parents are stored for context but never searched)
    _set_document_status(db, document.id, DocumentStatus.EMBEDDING)
    searchable = [position for position, draft in enumerate(drafts) if draft.role != "parent"]
    vectors = services.embedder.embed_documents(
        [drafts[position].embed_text for position in searchable]
    )

    # 4. Store, holding a lock so that the document cannot be deleted halfway
    current = db.get(Document, document.id, with_for_update=True, populate_existing=True)
    if current is None or current.status == DocumentStatus.DELETED:
        db.rollback()
        raise ParseError("Document was deleted during indexing")
    chunk_ids = _save_chunks(db, build, document.id, drafts)
    PgVectorStore(db).upsert(
        [
            VectorRecord(chunk_ids[position], build.id, document.id, vector)
            for position, vector in zip(searchable, vectors, strict=True)
        ]
    )
    _mark_indexed(build, current, item, parsed, len(drafts))
    db.commit()


def _save_chunks(
    db: Session, build: IndexBuild, document_id: uuid.UUID, drafts: list[ChunkDraft]
) -> list[uuid.UUID]:
    """Insert the chunk rows and return their ids, in the same order as `drafts`."""
    chunk_ids = [uuid.uuid4() for _ in drafts]
    rows = []
    for position, draft in enumerate(drafts):
        metadata = {
            "pages": draft.pages,
            "headings": draft.headings,
            "block_start": draft.block_start,
            "block_end": draft.block_end,
            "block_types": draft.block_types,
            "start_char": draft.start_char,
            "end_char": draft.end_char,
            "warnings": draft.warnings,
            "role": draft.role,
            **draft.extra,
        }
        if draft.context_prefix:
            metadata["context_prefix"] = draft.context_prefix
        rows.append(
            Chunk(
                id=chunk_ids[position],
                parent_chunk_id=None if draft.parent is None else chunk_ids[draft.parent],
                index_build_id=build.id,
                document_id=document_id,
                collection_id=build.collection_id,
                chunk_index=position,
                content=draft.content,
                content_hash=hashlib.sha256(draft.content.encode()).hexdigest(),
                token_count=draft.token_count,
                meta=metadata,
            )
        )
    # Parents first, because children reference them.
    db.add_all(row for row in rows if row.parent_chunk_id is None)
    db.flush()
    db.add_all(row for row in rows if row.parent_chunk_id is not None)
    db.flush()
    return chunk_ids


def _mark_indexed(
    build: IndexBuild,
    document: Document,
    item: IndexBuildDocument,
    parsed: ParsedDocument,
    chunk_count: int,
) -> None:
    """Record success on the document and on its entry in the build."""
    item.status = JobStatus.SUCCEEDED
    item.chunk_count = chunk_count
    item.warnings = parsed.warnings
    document.status = DocumentStatus.INDEXED
    document.parser_name = parsed.parser_name
    document.parser_version = parsed.parser_version
    document.chunking_config = {
        "strategy": build.chunking_strategy,
        "parameters": build.chunking_config,
    }


def _set_document_status(
    db: Session, document_id: uuid.UUID, status: DocumentStatus, **other_values
) -> None:
    """Update a document's status and commit. Deleted documents are left alone."""
    db.execute(
        update(Document)
        .where(Document.id == document_id, Document.status != DocumentStatus.DELETED)
        .values(status=status, updated_at=func.now(), **other_values)
    )
    db.commit()


def _parse(db: Session, storage: LocalStorage, document: Document) -> ParsedDocument:
    """Parse a document, reusing the saved result if the same parser produced it."""
    parser = parser_for(document.filename)
    cached = db.get(ParsedDocumentCache, document.id)
    if cached and (cached.parser_name, cached.parser_version) == (parser.name, parser.version):
        return ParsedDocument.model_validate(cached.content)

    parsed = parser.parse(storage.path(document.storage_key), document.filename)
    # Lock the row so that a concurrent delete cannot leave parser output behind.
    current = db.get(Document, document.id, with_for_update=True, populate_existing=True)
    if current is not None and current.status != DocumentStatus.DELETED:
        db.merge(
            ParsedDocumentCache(
                document_id=document.id,
                parser_name=parsed.parser_name,
                parser_version=parsed.parser_version,
                content=parsed.model_dump(),
            )
        )
    db.commit()
    return parsed
