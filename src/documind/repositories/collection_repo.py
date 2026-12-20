"""SQL for collections."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import select, text, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession

from documind.models import Collection


async def create(
    session: AsyncSession, *, name: str, ts_config: str, structural_markers: Sequence[str]
) -> Collection:
    collection = Collection(
        name=name, ts_config=ts_config, structural_markers=list(structural_markers)
    )
    session.add(collection)
    await session.flush()
    await session.refresh(collection)
    return collection


async def get(session: AsyncSession, collection_id: uuid.UUID) -> Collection | None:
    return await session.get(Collection, collection_id)


async def list_page(
    session: AsyncSession, *, limit: int, after: tuple[datetime, uuid.UUID] | None
) -> list[Collection]:
    query = select(Collection).order_by(Collection.created_at, Collection.id).limit(limit)
    if after is not None:
        query = query.where(tuple_(Collection.created_at, Collection.id) > tuple_(*after))
    return list((await session.scalars(query)).all())


async def bump_corpus_version(session: AsyncSession, collection_id: uuid.UUID) -> int:
    """Increment the cache generation (ADR-0006). Must run in the same transaction as the
    corpus change it announces."""
    result = await session.execute(
        update(Collection)
        .where(Collection.id == collection_id)
        .values(corpus_version=Collection.corpus_version + 1)
        .returning(Collection.corpus_version)
    )
    return int(result.scalar_one())


async def ts_config_of(session: AsyncSession, collection_id: uuid.UUID) -> str | None:
    value = await session.scalar(
        text("SELECT ts_config::text FROM collections WHERE id = :id"), {"id": collection_id}
    )
    return None if value is None else str(value)


async def chunking_settings(
    session: AsyncSession, collection_id: uuid.UUID
) -> tuple[str, tuple[str, ...]] | None:
    """(ts_config, structural_markers) of a collection, or None if it does not exist."""
    row = (
        await session.execute(
            text("SELECT ts_config::text, structural_markers FROM collections WHERE id = :id"),
            {"id": collection_id},
        )
    ).one_or_none()
    return None if row is None else (str(row[0]), tuple(row[1] or ()))


async def corpus_version(session: AsyncSession, collection_id: uuid.UUID) -> int | None:
    """The cache generation (ADR-0006), by primary key; ``None`` if the collection is gone."""
    value = await session.scalar(
        select(Collection.corpus_version).where(Collection.id == collection_id)
    )
    return None if value is None else int(value)
