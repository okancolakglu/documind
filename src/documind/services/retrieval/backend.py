"""Postgres search backend: each search opens its OWN session (ADR-0004).

An ``AsyncSession`` (one asyncpg connection) cannot run two statements at once. Running the
vector and lexical queries concurrently therefore needs two sessions, i.e. two pooled
connections; one shared session would serialise them or fail with "another operation is in
progress". The cost is that one query holds two connections, so size the pool accordingly.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import NotFoundError
from documind.domain.entities import ChunkHit
from documind.repositories import chunk_repo, collection_repo


def _missing(collection_id: uuid.UUID) -> NotFoundError:
    return NotFoundError(f"collection {collection_id} not found")


class PostgresSearchBackend:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        ef_search: int,
        lexical_match_all: bool = False,
    ) -> None:
        self._sessions = session_factory
        self._ef_search = ef_search
        self._match_all = lexical_match_all

    async def vector(
        self, collection_id: uuid.UUID, query_embedding: Sequence[float], k: int
    ) -> list[ChunkHit]:
        async with self._sessions() as session:
            if await collection_repo.ts_config_of(session, collection_id) is None:
                raise _missing(collection_id)
            return await chunk_repo.vector_search(
                session, collection_id, query_embedding, k, ef_search=self._ef_search
            )

    async def lexical(self, collection_id: uuid.UUID, query: str, k: int) -> list[ChunkHit]:
        async with self._sessions() as session:
            ts_config = await collection_repo.ts_config_of(session, collection_id)
            if ts_config is None:
                raise _missing(collection_id)
            return await chunk_repo.lexical_search(
                session, collection_id, query, k, ts_config=ts_config, match_all=self._match_all
            )
