"""HybridRetriever with an in-memory backend: modes, rerank order, concurrency and errors."""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence

import anyio
import pytest

from documind.core.errors import NotFoundError
from documind.domain.entities import ChunkHit, RetrievalMode
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.reranker.fake import FakeReranker
from documind.services.retrieval.hybrid import HybridRetriever, RetrievalSettings, sigmoid
from tests.unit.retrieval_support import cid, hit

COLLECTION = uuid.uuid4()


class StubBackend:
    def __init__(
        self,
        vector: list[ChunkHit],
        lexical: list[ChunkHit],
        *,
        vector_error: Exception | None = None,
        lexical_error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self._vector, self._lexical = vector, lexical
        self._vector_error, self._lexical_error = vector_error, lexical_error
        self._delay = delay
        self.calls: list[str] = []
        self.cancelled: list[str] = []
        self.started = anyio.Event()
        self.both_running = 0
        self._running = 0

    async def _run(
        self, name: str, error: Exception | None, hits: list[ChunkHit]
    ) -> list[ChunkHit]:
        self.calls.append(name)
        self._running += 1
        self.both_running = max(self.both_running, self._running)
        try:
            if error is not None:
                await anyio.sleep(0.01)
                raise error
            await anyio.sleep(self._delay)
            return hits
        except anyio.get_cancelled_exc_class():
            self.cancelled.append(name)
            raise
        finally:
            self._running -= 1

    async def vector(
        self, collection_id: uuid.UUID, query_embedding: Sequence[float], k: int
    ) -> list[ChunkHit]:
        return await self._run("vector", self._vector_error, self._vector[:k])

    async def lexical(self, collection_id: uuid.UUID, query: str, k: int) -> list[ChunkHit]:
        return await self._run("lexical", self._lexical_error, self._lexical[:k])


class CountingEmbeddings(FakeEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(dim=8)
        self.queries = 0

    async def embed_query(self, text: str) -> list[float]:
        self.queries += 1
        return await super().embed_query(text)


def retriever(backend: StubBackend, **settings: int) -> tuple[HybridRetriever, CountingEmbeddings]:
    embeddings = CountingEmbeddings()
    cfg = RetrievalSettings(**{"fusion_top_k": 10, "top_k": 3, **settings})
    return HybridRetriever(backend, embeddings, FakeReranker(), cfg), embeddings


VECTOR = [hit("a", 0.9, "alpha"), hit("b", 0.8, "beta"), hit("c", 0.7, "gamma")]
LEXICAL = [hit("c", 0.5, "gamma"), hit("d", 0.4, "delta kıdem tazminatı")]


async def test_vector_mode_never_calls_lexical_and_ranks_by_cosine() -> None:
    backend = StubBackend(VECTOR, LEXICAL)
    r, _ = retriever(backend)
    result = await r.retrieve("q", COLLECTION, RetrievalMode.VECTOR)
    assert backend.calls == ["vector"]
    assert [x.hit.chunk_id for x in result.results] == [cid("a"), cid("b"), cid("c")]
    assert [x.score for x in result.results] == [0.9, 0.8, 0.7]
    assert result.fused == []
    assert {"total", "embed", "vector"} <= set(result.timings_ms)
    assert "lexical" not in result.timings_ms


async def test_hybrid_mode_fuses_both_lists_with_ranks() -> None:
    backend = StubBackend(VECTOR, LEXICAL)
    r, _ = retriever(backend, top_k=4)
    result = await r.retrieve("q", COLLECTION, RetrievalMode.HYBRID)
    ids = [x.hit.chunk_id for x in result.results]
    assert ids[0] == cid("c")  # the only chunk in both lists
    assert set(ids) == {cid(n) for n in "abcd"}
    top = result.results[0]
    assert top.ranks == {"vector": 3, "lexical": 1}
    assert top.score == pytest.approx(1 / 63 + 1 / 61)
    assert top.rerank_score is None
    assert {"vector", "lexical", "fusion"} <= set(result.timings_ms)


async def test_rerank_orders_by_cross_encoder_probability() -> None:
    backend = StubBackend(VECTOR, LEXICAL)
    r, _ = retriever(backend, top_k=2)
    result = await r.retrieve("kıdem tazminatı", COLLECTION, RetrievalMode.HYBRID_RERANK)
    assert result.results[0].hit.chunk_id == cid("d")  # full word overlap
    assert 0.0 <= result.results[1].score <= result.results[0].score <= 1.0
    assert result.results[0].rerank_score == result.results[0].score
    assert len(result.results) == 2
    assert "rerank" in result.timings_ms


async def test_given_query_embedding_skips_the_embedding_call() -> None:
    backend = StubBackend(VECTOR, LEXICAL)
    r, embeddings = retriever(backend)
    result = await r.retrieve("q", COLLECTION, RetrievalMode.HYBRID, query_embedding=[0.0] * 8)
    assert embeddings.queries == 0
    assert "embed" not in result.timings_ms


async def test_searches_run_concurrently() -> None:
    backend = StubBackend(VECTOR, LEXICAL, delay=0.05)
    r, _ = retriever(backend)
    await r.retrieve("q", COLLECTION, RetrievalMode.HYBRID)
    assert backend.both_running == 2


async def test_one_search_failing_cancels_the_other_and_keeps_the_error_type() -> None:
    backend = StubBackend(
        VECTOR, LEXICAL, lexical_error=NotFoundError("collection x not found"), delay=5.0
    )
    r, _ = retriever(backend)
    with anyio.fail_after(2):  # the slow vector search must not be awaited to completion
        with pytest.raises(NotFoundError, match="collection x"):
            await r.retrieve("q", COLLECTION, RetrievalMode.HYBRID)
    assert backend.cancelled == ["vector"]


async def test_empty_results_are_fine_in_every_mode() -> None:
    for mode in RetrievalMode:
        r, _ = retriever(StubBackend([], []))
        result = await r.retrieve("q", COLLECTION, mode)
        assert result.results == []


def test_sigmoid_is_stable_for_extreme_logits() -> None:
    assert sigmoid(0.0) == 0.5
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0
    assert sigmoid(2.0) == pytest.approx(1 / (1 + math.exp(-2.0)))
