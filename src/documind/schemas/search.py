"""DTOs for the retrieval debug endpoint ``/v1/search`` (disabled in production)."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field

from documind.domain.entities import RetrievalMode

MAX_SEARCH_TOP_K = 50


class SearchRequest(BaseModel):
    collection_id: uuid.UUID
    query: str = Field(min_length=1, max_length=2000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int | None = Field(default=None, ge=1, le=MAX_SEARCH_TOP_K)


class SearchHitOut(BaseModel):
    rank: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document: str | None
    page_start: int
    page_end: int
    section_path: str | None
    score: float
    preview: str


class FusedHitOut(SearchHitOut):
    vector_rank: int | None
    lexical_rank: int | None


class ResultOut(FusedHitOut):
    rrf_score: float | None
    rerank_score: float | None


class SearchStagesOut(BaseModel):
    vector: list[SearchHitOut]
    lexical: list[SearchHitOut]
    fused: list[FusedHitOut]


class SearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    collection_id: uuid.UUID
    results: list[ResultOut]
    stages: SearchStagesOut
    timings_ms: dict[str, float]
