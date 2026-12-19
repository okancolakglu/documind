"""SQL for chunks."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from documind.models import Chunk

_INSERT_BATCH = 500


async def replace_for_document(
    session: AsyncSession, document_id: uuid.UUID, rows: Sequence[dict[str, Any]]
) -> None:
    """Delete-then-insert inside the caller's transaction: the atomic swap of ADR-0002."""
    await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
    for start in range(0, len(rows), _INSERT_BATCH):
        await session.execute(insert(Chunk), list(rows[start : start + _INSERT_BATCH]))


async def list_for_document(session: AsyncSession, document_id: uuid.UUID) -> list[Chunk]:
    query = select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
    return list((await session.scalars(query)).all())
