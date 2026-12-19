"""The eval embedding cache: hits avoid the model, and any fingerprint change invalidates."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import pytest
from evals.embedding_cache import CachedEmbeddings, EmbeddingFingerprint, EmbeddingStore

BASE = EmbeddingFingerprint("BAAI/bge-m3", "5617a9f", normalize=True, max_seq_length=1024)


class CountingModel:
    model_name = "BAAI/bge-m3"
    dim = 3

    def __init__(self) -> None:
        self.documents = 0
        self.queries = 0

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents += len(texts)
        return [[float(len(t)), 0.5, 0.25] for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.queries += 1
        return [float(len(text)), 1.0, 0.0]


@pytest.fixture
def store(tmp_path: Path) -> EmbeddingStore:
    return EmbeddingStore(tmp_path / "cache.sqlite")


async def test_second_run_is_served_from_the_store(store: EmbeddingStore) -> None:
    model = CountingModel()
    first = await CachedEmbeddings(model, BASE, store).embed_documents(["a", "bb", "a"])
    cached = CachedEmbeddings(model, BASE, store)
    second = await cached.embed_documents(["bb", "a"])
    assert model.documents == 3  # the first run embeds everything once
    assert second == [first[1], first[0]]
    assert (cached.hits, cached.misses) == (2, 0)


async def test_query_and_document_embeddings_do_not_share_entries(store: EmbeddingStore) -> None:
    model = CountingModel()
    cached = CachedEmbeddings(model, BASE, store)
    doc = await cached.embed_documents(["same text"])
    query = await cached.embed_query("same text")
    assert doc[0] != query  # the query vector came from embed_query, not from the doc entry
    assert (model.documents, model.queries) == (1, 1)


@pytest.mark.parametrize(
    "change",
    [
        {"model": "BAAI/bge-m3-other"},
        {"revision": "abcdef0"},
        {"normalize": False},
        {"max_seq_length": 512},
    ],
)
async def test_any_setting_change_invalidates_the_cache(
    store: EmbeddingStore, change: dict[str, object]
) -> None:
    model = CountingModel()
    await CachedEmbeddings(model, BASE, store).embed_documents(["kıdem tazminatı"])
    changed = CachedEmbeddings(model, dataclasses.replace(BASE, **change), store)  # type: ignore[arg-type]
    await changed.embed_documents(["kıdem tazminatı"])
    assert model.documents == 2
    assert (changed.hits, changed.misses) == (0, 1)


async def test_values_are_float32_round_tripped_on_first_use(store: EmbeddingStore) -> None:
    class Precise(CountingModel):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return [[0.1, 0.2, 0.3] for _ in texts]

    model = Precise()
    fresh = await CachedEmbeddings(model, BASE, store).embed_documents(["x"])
    again = await CachedEmbeddings(model, BASE, store).embed_documents(["x"])
    assert fresh == again  # identical whether computed now or read back
    assert fresh[0][0] != 0.1  # float32 value, as pgvector would store it
