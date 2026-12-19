"""Deterministic fake reranker based on word overlap.

The relevance probability is the fraction of distinct query words that occur in the passage. It
is returned as a **logit**, just like a real cross-encoder. Callers apply a sigmoid and get the
probability back, so the evidence gate (ADR-0005) behaves the same with fake and real rerankers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from documind.providers._text import tokenize

_EPSILON = 1e-3  # keeps the logit finite for 0% and 100% overlap


def overlap_probability(query: str, passage: str) -> float:
    query_terms = set(tokenize(query))
    if not query_terms:
        return _EPSILON
    covered = len(query_terms & set(tokenize(passage))) / len(query_terms)
    return min(max(covered, _EPSILON), 1.0 - _EPSILON)


def to_logit(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


class FakeReranker:
    def __init__(self, model_name: str = "fake-overlap-reranker") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        return [to_logit(overlap_probability(query, passage)) for passage in passages]
