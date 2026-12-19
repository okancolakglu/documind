"""SQL for documents."""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from datetime import datetime

from sqlalchemy import delete, func, select, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession

from documind.domain.entities import DocumentStatus
from documind.models import Document


async def get(session: AsyncSession, document_id: uuid.UUID) -> Document | None:
    return await session.get(Document, document_id, populate_existing=True)


async def get_for_update(session: AsyncSession, document_id: uuid.UUID) -> Document | None:
    """Lock the row. Swap, upload-new-version and delete lock the document first, so the lock
    order (document, then job, then collection) is the same everywhere and they cannot
    deadlock."""
    return await session.scalar(
        select(Document)
        .where(Document.id == document_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


async def get_by_sha(
    session: AsyncSession, collection_id: uuid.UUID, content_sha256: str
) -> Document | None:
    return await session.scalar(
        select(Document).where(
            Document.collection_id == collection_id, Document.content_sha256 == content_sha256
        )
    )


async def get_by_filename_for_update(
    session: AsyncSession, collection_id: uuid.UUID, filename: str
) -> Document | None:
    return await session.scalar(
        select(Document)
        .where(Document.collection_id == collection_id, Document.filename == filename)
        .with_for_update()
    )


async def add(session: AsyncSession, document: Document) -> Document:
    session.add(document)
    await session.flush()
    await session.refresh(document)
    return document


async def list_page(
    session: AsyncSession,
    collection_id: uuid.UUID,
    *,
    limit: int,
    after: tuple[datetime, uuid.UUID] | None,
) -> list[Document]:
    """Keyset pagination on (created_at, id), served by ix_documents_collection_created."""
    query = (
        select(Document)
        .where(Document.collection_id == collection_id)
        .order_by(Document.created_at, Document.id)
        .limit(limit)
    )
    if after is not None:
        query = query.where(tuple_(Document.created_at, Document.id) > tuple_(*after))
    return list((await session.scalars(query)).all())


async def delete_returning(session: AsyncSession, document_id: uuid.UUID) -> Document | None:
    document = await get_for_update(session, document_id)
    if document is None:
        return None
    await session.execute(delete(Document).where(Document.id == document_id))
    return document


async def mark_processing_if_pending(session: AsyncSession, document_id: uuid.UUID) -> None:
    # A READY document being re-indexed stays READY (ADR-0002).
    await session.execute(
        update(Document)
        .where(Document.id == document_id, Document.status == DocumentStatus.PENDING)
        .values(status=DocumentStatus.PROCESSING, updated_at=func.now())
    )


async def mark_pending_if_processing(session: AsyncSession, document_id: uuid.UUID) -> None:
    await session.execute(
        update(Document)
        .where(Document.id == document_id, Document.status == DocumentStatus.PROCESSING)
        .values(status=DocumentStatus.PENDING, updated_at=func.now())
    )


async def mark_failed_unless_ready(
    session: AsyncSession, document_id: uuid.UUID, error_message: str
) -> None:
    """First ingestion fails the document. A failed re-index leaves a READY document as it is;
    the error is visible in latest_job.last_error (ADR-0002)."""
    await session.execute(
        update(Document)
        .where(Document.id == document_id, Document.status != DocumentStatus.READY)
        .values(status=DocumentStatus.FAILED, error_message=error_message, updated_at=func.now())
    )


async def mark_ready(
    session: AsyncSession, document_id: uuid.UUID, *, page_count: int, chunk_count: int
) -> int:
    result = await session.execute(
        update(Document)
        .where(Document.id == document_id)
        .values(
            status=DocumentStatus.READY,
            version=Document.version + 1,
            page_count=page_count,
            chunk_count=chunk_count,
            error_message=None,
            processed_at=func.now(),
            updated_at=func.now(),
        )
        .returning(Document.version)
    )
    return int(result.scalar_one())


async def filenames(
    session: AsyncSession, document_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, str]:
    """One query for the display names of many documents (search results)."""
    ids = list(set(document_ids))
    if not ids:
        return {}
    rows = await session.execute(select(Document.id, Document.filename).where(Document.id.in_(ids)))
    return {row.id: row.filename for row in rows}
