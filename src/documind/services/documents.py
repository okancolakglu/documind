"""Document use cases: read, list, delete."""

from __future__ import annotations

import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import NotFoundError
from documind.core.logging import get_logger
from documind.domain.ports import FileStorage
from documind.models import Document, IngestionJob
from documind.repositories import collection_repo, document_repo, job_repo
from documind.services.pagination import Cursor, Page

logger = get_logger(__name__)


class DocumentService:
    def __init__(
        self, session_factory: async_sessionmaker[AsyncSession], storage: FileStorage
    ) -> None:
        self._sessions = session_factory
        self._storage = storage

    async def get(self, document_id: uuid.UUID) -> tuple[Document, IngestionJob | None]:
        async with self._sessions() as session:
            document = await document_repo.get(session, document_id)
            if document is None:
                msg = f"document {document_id} not found"
                raise NotFoundError(msg)
            return document, await job_repo.latest_for_document(session, document_id)

    async def list(
        self, collection_id: uuid.UUID, *, limit: int, cursor: str | None
    ) -> Page[Document]:
        after = Cursor.decode(cursor) if cursor else None
        async with self._sessions() as session:
            if await collection_repo.get(session, collection_id) is None:
                msg = f"collection {collection_id} not found"
                raise NotFoundError(msg)
            items = await document_repo.list_page(
                session, collection_id, limit=limit + 1, after=after.key if after else None
            )
        return Page.from_items(items, limit, key=lambda d: (d.created_at, d.id))

    async def delete(self, document_id: uuid.UUID) -> None:
        """Delete the document (chunks and jobs cascade) and bump corpus_version in the SAME
        transaction, so the cache generation changes exactly when the chunks disappear
        (ADR-0006)."""
        async with self._sessions() as session, session.begin():
            document = await document_repo.delete_returning(session, document_id)
            if document is None:
                msg = f"document {document_id} not found"
                raise NotFoundError(msg)
            uri = document.storage_uri
            await collection_repo.bump_corpus_version(session, document.collection_id)
        try:
            await self._storage.delete(uri)
        except Exception as exc:  # best effort after commit; an orphan blob is harmless
            logger.warning("blob_delete_failed", uri=uri, exc_info=exc)
