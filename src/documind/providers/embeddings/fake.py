"""Deterministic fake embedding provider based on feature hashing.

Each word and each character trigram of a word is hashed into one of ``dim`` buckets with a
signed weight, and the vector is L2-normalised. Texts that share words or word fragments share
buckets, so similar texts get a higher cosine similarity. This is enough to test retrieval logic
without downloading a model.

``blake2b`` is used instead of the built-in ``hash()``: the latter is salted per process
(PYTHONHASHSEED), which would make vectors differ between runs.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from hashlib import blake2b

from documind.providers._text import tokenize

_WORD_WEIGHT = 1.0
_TRIGRAM_WEIGHT = 0.5
_EMPTY_FEATURE = "\x00empty"


class FakeEmbeddingProvider:
    def __init__(self, dim: int = 1024, model_name: str = "fake-hash-embedding") -> None:
        if dim < 1:
            msg = "dim must be positive"
            raise ValueError(msg)
        self._dim = dim
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_sync(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self.embed_sync(text)

    def embed_sync(self, text: str) -> list[float]:
        """Pure, synchronous embedding: same text gives the same unit vector."""
        vector = [0.0] * self._dim
        for feature, weight in _features(text):
            digest = blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign * weight
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            # Opposite-signed features cancelled out exactly. Fall back to the vector of the
            # empty text (a single feature, so never zero). That keeps the result a unit vector,
            # so cosine stays defined.
            return self.embed_sync("")
        return [x / norm for x in vector]


def _features(text: str) -> Iterator[tuple[str, float]]:
    tokens = tokenize(text)
    if not tokens:
        yield _EMPTY_FEATURE, 1.0
        return
    for token in tokens:
        yield f"w:{token}", _WORD_WEIGHT
        padded = f"#{token}#"
        for i in range(len(padded) - 2):
            yield f"c:{padded[i : i + 3]}", _TRIGRAM_WEIGHT
