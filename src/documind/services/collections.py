"""Collection use cases."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import ConflictError
from documind.models import Collection
from documind.repositories import collection_repo
from documind.services.ingestion.markers import (
    DEFAULT_STRUCTURAL_MARKERS,
    validate_marker_patterns,
)
from documind.services.pagination import Cursor, Page


class CollectionService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = session_factory

    async def create(
        self, *, name: str, ts_config: str, structural_markers: Sequence[str] | None = None
    ) -> Collection:
        """``structural_markers=None`` stores the current defaults on the row, so a later
        change of the defaults never silently re-chunks an existing collection."""
        markers = validate_marker_patterns(
            DEFAULT_STRUCTURAL_MARKERS if structural_markers is None else structural_markers
        )
        try:
            async with self._sessions() as session, session.begin():
                return await collection_repo.create(
                    session, name=name, ts_config=ts_config, structural_markers=markers
                )
        except IntegrityError as exc:
            msg = f"a collection named {name!r} already exists"
            raise ConflictError(msg) from exc

    async def list(self, *, limit: int, cursor: str | None) -> Page[Collection]:
        after = Cursor.decode(cursor) if cursor else None
        async with self._sessions() as session:
            items = await collection_repo.list_page(
                session, limit=limit + 1, after=after.key if after else None
            )
        return Page.from_items(items, limit, key=lambda c: (c.created_at, c.id))

    async def get(self, collection_id: uuid.UUID) -> Collection | None:
        async with self._sessions() as session:
            return await collection_repo.get(session, collection_id)
