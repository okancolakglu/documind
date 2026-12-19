"""Disk cache for embeddings used by the eval runner (ADR-0013).

Re-embedding the corpus with bge-m3 on CPU takes minutes. The cache makes repeated eval runs
fast *without* making them less reproducible. Its key covers everything that changes a vector:

    sha256(model | revision | normalize_embeddings | max_seq_length | kind | sha256(text))

``kind`` separates query and document embeddings, because some models embed them differently.
Change any of these and every key changes, so stale vectors are never reused. Nothing needs
invalidating by hand.

Vectors are stored as float32. pgvector stores ``vector`` as float4 too, so this adds no error
compared with ingesting fresh embeddings.
"""

from __future__ import annotations

import array
import hashlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from documind.domain.ports import EmbeddingProvider

Kind = Literal["query", "document"]


@dataclass(frozen=True, slots=True)
class EmbeddingFingerprint:
    model: str
    revision: str
    normalize: bool
    max_seq_length: int

    def key(self, text: str, kind: Kind) -> str:
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        raw = "|".join(
            (
                self.model,
                self.revision,
                str(self.normalize),
                str(self.max_seq_length),
                kind,
                text_hash,
            )
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class EmbeddingStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, data BLOB)")

    def get_many(self, keys: Sequence[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        for start in range(0, len(keys), 500):
            batch = list(keys[start : start + 500])
            marks = ",".join("?" * len(batch))
            for key, data in self._db.execute(
                f"SELECT key, data FROM vectors WHERE key IN ({marks})",  # noqa: S608 - placeholders only
                batch,
            ):
                found[key] = array.array("f", data).tolist()
        return found

    def put_many(self, items: dict[str, list[float]]) -> None:
        self._db.executemany(
            "INSERT OR REPLACE INTO vectors (key, data) VALUES (?, ?)",
            [(k, array.array("f", v).tobytes()) for k, v in items.items()],
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()


class CachedEmbeddings:
    """An ``EmbeddingProvider`` that consults the store before calling the real model."""

    def __init__(
        self, inner: EmbeddingProvider, fingerprint: EmbeddingFingerprint, store: EmbeddingStore
    ) -> None:
        self._inner = inner
        self._fingerprint = fingerprint
        self._store = store
        self.hits = 0
        self.misses = 0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def dim(self) -> int:
        return self._inner.dim

    async def _embed(self, texts: Sequence[str], kind: Kind) -> list[list[float]]:
        keys = [self._fingerprint.key(t, kind) for t in texts]
        found = self._store.get_many(keys)
        missing = [i for i, k in enumerate(keys) if k not in found]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        if missing:
            todo = [texts[i] for i in missing]
            if kind == "query":
                fresh = [await self._inner.embed_query(t) for t in todo]
            else:
                fresh = await self._inner.embed_documents(todo)
            # Round-trip through float32 now, so a fresh run and a cached run see equal vectors.
            new = {
                keys[i]: array.array("f", v).tolist() for i, v in zip(missing, fresh, strict=True)
            }
            self._store.put_many(new)
            found.update(new)
        return [found[k] for k in keys]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, "document")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "query"))[0]
