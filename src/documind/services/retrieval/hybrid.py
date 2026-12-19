"""Hybrid retriever: vector + lexical, RRF fusion, optional cross-encoder rerank (ADR-0004).

Modes (the A/B/C ablation of ADR-0008):

* ``vector``         - dense search only, ranked by cosine similarity
* ``hybrid``         - dense + lexical, fused with RRF
* ``hybrid_rerank``  - hybrid, then the top ``fusion_top_k`` are reranked by a cross-encoder

The two searches run concurrently in one task group, each on its own session. If one fails,
the task group cancels the other and raises an ``ExceptionGroup``; ``except*`` unwraps it so
callers (API error handlers, the eval runner) see the original exception type.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import anyio

from documind.core.config import Settings
from documind.domain.entities import ChunkHit, RetrievalMode
from documind.domain.ports import EmbeddingProvider, Reranker
from documind.observability.stopwatch import Stopwatch
from documind.services.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion


class SearchBackend(Protocol):
    async def vector(
        self, collection_id: uuid.UUID, query_embedding: Sequence[float], k: int
    ) -> list[ChunkHit]: ...

    async def lexical(self, collection_id: uuid.UUID, query: str, k: int) -> list[ChunkHit]: ...


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    vector_top_k: int = 50
    lexical_top_k: int = 50
    rrf_k: int = 60
    fusion_top_k: int = 20  # candidates kept after fusion = reranker input size (ADR-0012)
    top_k: int = 5  # final results
    # Weight of the lexical list in RRF. 1.0 = plain RRF, the production setting; other values
    # are for the evaluation's weighted-RRF experiment only and are not read from Settings.
    lexical_weight: float = 1.0

    @classmethod
    def from_settings(cls, settings: Settings) -> RetrievalSettings:
        return cls(
            vector_top_k=settings.vector_top_k,
            lexical_top_k=settings.lexical_top_k,
            rrf_k=settings.rrf_k,
            fusion_top_k=settings.fusion_top_k,
            top_k=settings.rerank_top_k,
        )


@dataclass(frozen=True, slots=True)
class RankedChunk:
    hit: ChunkHit
    rank: int  # 1-based, final order
    score: float  # cosine (vector), RRF (hybrid) or sigmoid(rerank logit) (hybrid_rerank)
    rrf_score: float | None = None
    ranks: Mapping[str, int | None] = field(default_factory=dict)  # rank per search list
    rerank_score: float | None = None  # probability in [0, 1]


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    mode: RetrievalMode
    query: str
    vector_hits: list[ChunkHit]
    lexical_hits: list[ChunkHit]
    fused: list[FusedCandidate]  # empty in vector mode
    results: list[RankedChunk]
    timings_ms: dict[str, float]


def sigmoid(logit: float) -> float:
    """Numerically stable logistic function."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    z = math.exp(logit)
    return z / (1.0 + z)


class HybridRetriever:
    def __init__(
        self,
        backend: SearchBackend,
        embeddings: EmbeddingProvider,
        reranker: Reranker,
        settings: RetrievalSettings,
    ) -> None:
        self._backend = backend
        self._embeddings = embeddings
        self._reranker = reranker
        self._settings = settings

    async def retrieve(
        self,
        query: str,
        collection_id: uuid.UUID,
        mode: RetrievalMode,
        *,
        query_embedding: Sequence[float] | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """``query_embedding`` lets a caller that already embedded the query (the semantic
        cache, Phase 5) skip the second embedding call."""
        cfg = self._settings
        limit = top_k or cfg.top_k
        watch = Stopwatch()
        async with watch.stage("total"):
            if query_embedding is None:
                async with watch.stage("embed"):
                    query_embedding = await self._embeddings.embed_query(query)
            vector_hits, lexical_hits = await self._search(
                query,
                collection_id,
                query_embedding,
                lexical=mode is not RetrievalMode.VECTOR,
                watch=watch,
            )
            fused: list[FusedCandidate] = []
            if mode is RetrievalMode.VECTOR:
                results = [
                    RankedChunk(hit=h, rank=i, score=h.score, ranks={"vector": i})
                    for i, h in enumerate(vector_hits[:limit], start=1)
                ]
            else:
                async with watch.stage("fusion"):
                    fused = reciprocal_rank_fusion(
                        {"vector": vector_hits, "lexical": lexical_hits},
                        k=cfg.rrf_k,
                        limit=cfg.fusion_top_k,
                        weights={"lexical": cfg.lexical_weight},
                    )
                if mode is RetrievalMode.HYBRID:
                    results = [
                        _from_fused(c, i, c.rrf_score) for i, c in enumerate(fused[:limit], 1)
                    ]
                else:
                    async with watch.stage("rerank"):
                        results = await self._rerank(query, fused, limit)
        return RetrievalResult(
            mode=mode,
            query=query,
            vector_hits=vector_hits,
            lexical_hits=lexical_hits,
            fused=fused,
            results=results,
            timings_ms=watch.timings_ms,
        )

    async def _search(
        self,
        query: str,
        collection_id: uuid.UUID,
        query_embedding: Sequence[float],
        *,
        lexical: bool,
        watch: Stopwatch,
    ) -> tuple[list[ChunkHit], list[ChunkHit]]:
        cfg = self._settings
        found: dict[str, list[ChunkHit]] = {"vector": [], "lexical": []}

        async def run_vector() -> None:
            async with watch.stage("vector"):
                found["vector"] = await self._backend.vector(
                    collection_id, query_embedding, cfg.vector_top_k
                )

        async def run_lexical() -> None:
            async with watch.stage("lexical"):
                found["lexical"] = await self._backend.lexical(
                    collection_id, query, cfg.lexical_top_k
                )

        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(run_vector)
                if lexical:
                    tg.start_soon(run_lexical)
        except* Exception as group:
            # The sibling was cancelled; surface the first real error, not the group.
            raise group.exceptions[0] from None
        return found["vector"], found["lexical"]

    async def _rerank(
        self, query: str, fused: Sequence[FusedCandidate], limit: int
    ) -> list[RankedChunk]:
        if not fused:
            return []
        logits = await self._reranker.rerank(query, [c.hit.passage for c in fused])
        scored = [
            (sigmoid(logit), position, c)
            for position, (logit, c) in enumerate(zip(logits, fused, strict=True))
        ]
        # Ties keep the fused order, which is itself deterministic.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            _from_fused(c, rank, probability, rerank_score=probability)
            for rank, (probability, _, c) in enumerate(scored[:limit], start=1)
        ]


def _from_fused(
    candidate: FusedCandidate, rank: int, score: float, *, rerank_score: float | None = None
) -> RankedChunk:
    return RankedChunk(
        hit=candidate.hit,
        rank=rank,
        score=score,
        rrf_score=candidate.rrf_score,
        ranks=candidate.ranks,
        rerank_score=rerank_score,
    )
