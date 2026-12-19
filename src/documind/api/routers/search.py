"""Retrieval debug endpoint: every stage's candidates and timings for one query.

Registered only outside production (see ``create_app``): it exposes raw chunk text and
internal scores, which is useful for tuning and evaluation but not for end users.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Query

from documind.api.deps import SearchServiceDep
from documind.domain.entities import ChunkHit, RetrievalMode
from documind.schemas.search import (
    MAX_SEARCH_TOP_K,
    FusedHitOut,
    ResultOut,
    SearchHitOut,
    SearchRequest,
    SearchResponse,
    SearchStagesOut,
)
from documind.services.retrieval.fusion import FusedCandidate
from documind.services.retrieval.hybrid import RetrievalResult

router = APIRouter(prefix="/v1/search", tags=["search (debug)"])

_PREVIEW_CHARS = 240


@router.get("")
async def search_get(
    service: SearchServiceDep,
    collection_id: uuid.UUID,
    q: Annotated[str, Query(min_length=1, max_length=2000)],
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
    top_k: Annotated[int | None, Query(ge=1, le=MAX_SEARCH_TOP_K)] = None,
) -> SearchResponse:
    request = SearchRequest(collection_id=collection_id, query=q, mode=mode, top_k=top_k)
    return await search_post(request, service)


@router.post("")
async def search_post(request: SearchRequest, service: SearchServiceDep) -> SearchResponse:
    result, names = await service.search(
        request.query, request.collection_id, request.mode, top_k=request.top_k
    )
    return _response(request.collection_id, result, names)


def _hit(hit: ChunkHit, rank: int, score: float, names: dict[uuid.UUID, str]) -> SearchHitOut:
    return SearchHitOut(
        rank=rank,
        chunk_id=hit.chunk_id,
        document_id=hit.document_id,
        document=names.get(hit.document_id),
        page_start=hit.page_start,
        page_end=hit.page_end,
        section_path=hit.section_path,
        score=score,
        preview=hit.content[:_PREVIEW_CHARS],
    )


def _fused(c: FusedCandidate, rank: int, names: dict[uuid.UUID, str]) -> FusedHitOut:
    base = _hit(c.hit, rank, c.rrf_score, names)
    return FusedHitOut(
        **base.model_dump(), vector_rank=c.ranks.get("vector"), lexical_rank=c.ranks.get("lexical")
    )


def _response(
    collection_id: uuid.UUID, result: RetrievalResult, names: dict[uuid.UUID, str]
) -> SearchResponse:
    results = [
        ResultOut(
            **_hit(r.hit, r.rank, r.score, names).model_dump(),
            vector_rank=r.ranks.get("vector"),
            lexical_rank=r.ranks.get("lexical"),
            rrf_score=r.rrf_score,
            rerank_score=r.rerank_score,
        )
        for r in result.results
    ]
    return SearchResponse(
        query=result.query,
        mode=result.mode,
        collection_id=collection_id,
        results=results,
        stages=SearchStagesOut(
            vector=[_hit(h, i, h.score, names) for i, h in enumerate(result.vector_hits, 1)],
            lexical=[_hit(h, i, h.score, names) for i, h in enumerate(result.lexical_hits, 1)],
            fused=[_fused(c, i, names) for i, c in enumerate(result.fused, 1)],
        ),
        timings_ms=result.timings_ms,
    )
