"""Test doubles for the query path: chunks, retrieval results, a stub retriever and catalog."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from documind.domain.entities import ChunkHit, RetrievalMode
from documind.services.retrieval.hybrid import RankedChunk, RetrievalResult

_NS = uuid.UUID("11111111-1111-1111-1111-111111111111")
COLLECTION = uuid.uuid5(_NS, "collection")
DOC_TR = uuid.uuid5(_NS, "is_kanunu_4857.pdf")
DOC_EN = uuid.uuid5(_NS, "nist_ai_rmf_1_0.pdf")
NAMES = {DOC_TR: "is_kanunu_4857.pdf", DOC_EN: "nist_ai_rmf_1_0.pdf"}

TR_TEXT = (
    "Kadın işçilerin doğumdan önce sekiz ve doğumdan sonra onaltı hafta olmak üzere toplam "
    "yirmidört haftalık süre için çalıştırılmamaları esastır. Çoğul gebelik halinde doğumdan "
    "önce çalıştırılmayacak sekiz haftalık süreye iki hafta süre eklenir."
)
EN_TEXT = (
    "Characteristics of trustworthy AI systems include: valid and reliable, safe, secure and "
    "resilient, accountable and transparent, explainable and interpretable, privacy-enhanced, "
    "and fair with harmful bias managed."
)


def chunk(
    name: str,
    content: str,
    *,
    document_id: uuid.UUID = DOC_TR,
    section: str | None = "Madde 74",
    pages: tuple[int, int] = (27, 27),
) -> ChunkHit:
    return ChunkHit(
        chunk_id=uuid.uuid5(_NS, name),
        document_id=document_id,
        chunk_index=0,
        content=content,
        section_path=section,
        page_start=pages[0],
        page_end=pages[1],
        score=0.0,
    )


TR_HIT = chunk("tr", TR_TEXT)
EN_HIT = chunk(
    "en", EN_TEXT, document_id=DOC_EN, section="3 AI Risks and Trustworthiness", pages=(17, 18)
)


def ranked(
    hits: Sequence[ChunkHit], scores: Sequence[float | None] | None = None
) -> list[RankedChunk]:
    scores = scores if scores is not None else [None] * len(hits)
    return [
        RankedChunk(hit=h, rank=i, score=s or 0.0, rerank_score=s)
        for i, (h, s) in enumerate(zip(hits, scores, strict=True), start=1)
    ]


class StubRetriever:
    def __init__(self, results: list[RankedChunk]) -> None:
        self.results = results
        self.calls: list[tuple[str, uuid.UUID, RetrievalMode]] = []
        self.embeddings: list[Sequence[float] | None] = []

    async def retrieve(
        self,
        query: str,
        collection_id: uuid.UUID,
        mode: RetrievalMode,
        *,
        query_embedding: Sequence[float] | None = None,
    ) -> RetrievalResult:
        self.calls.append((query, collection_id, mode))
        self.embeddings.append(query_embedding)
        return RetrievalResult(
            mode=mode,
            query=query,
            vector_hits=[r.hit for r in self.results],
            lexical_hits=[],
            fused=[],
            results=self.results,
            timings_ms={"vector": 2.0, "rerank": 3.0, "total": 5.0},
        )


class StubCatalog:
    def __init__(self, *, exists: bool = True, corpus_version: int = 1) -> None:
        self.exists = exists
        self.version = corpus_version

    async def corpus_version(self, collection_id: uuid.UUID) -> int | None:
        return self.version if self.exists else None

    async def document_names(self, document_ids: set[uuid.UUID]) -> dict[uuid.UUID, str]:
        return {d: NAMES[d] for d in document_ids if d in NAMES}
