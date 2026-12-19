"""Debug search use case behind ``/v1/search``: a retrieval run plus document names."""

from __future__ import annotations

import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.domain.entities import RetrievalMode
from documind.repositories import document_repo
from documind.services.retrieval.hybrid import HybridRetriever, RetrievalResult


class SearchService:
    def __init__(
        self, retriever: HybridRetriever, session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        self._retriever = retriever
        self._sessions = session_factory

    async def search(
        self, query: str, collection_id: uuid.UUID, mode: RetrievalMode, *, top_k: int | None
    ) -> tuple[RetrievalResult, dict[uuid.UUID, str]]:
        result = await self._retriever.retrieve(query, collection_id, mode, top_k=top_k)
        ids = {h.document_id for h in (*result.vector_hits, *result.lexical_hits)}
        async with self._sessions() as session:
            names = await document_repo.filenames(session, ids)
        return result, names
