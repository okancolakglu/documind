"""L1 + L2 behind the orchestrator's ``AnswerCache`` port (ADR-0006).

Every Redis error is logged (once per outage, by the circuit) and treated as a miss: the cache
can make a query faster, never make it fail.
"""

from __future__ import annotations

from collections.abc import Sequence

from documind.domain.cache_keys import cache_signature
from documind.services.cache.exact_cache import ExactCache
from documind.services.cache.scope import CacheHit, CacheScope, SemanticLookup
from documind.services.cache.semantic_cache import SemanticCache


class TwoLevelAnswerCache:
    def __init__(
        self,
        exact: ExactCache,
        semantic: SemanticCache,
        *,
        negation_signature: bool = False,
        direction_signature: bool = False,
    ) -> None:
        self._exact = exact
        self._semantic = semantic
        self._negation = negation_signature
        self._direction = direction_signature

    def signature(self, question: str, scope: CacheScope) -> frozenset[str]:
        return cache_signature(
            question, scope.language, negation=self._negation, direction=self._direction
        )

    async def get_exact(self, scope: CacheScope, question: str) -> CacheHit | None:
        return await self._exact.get(scope, question)

    async def get_semantic(
        self, scope: CacheScope, question: str, embedding: Sequence[float]
    ) -> SemanticLookup | None:
        return await self._semantic.get(scope, embedding, self.signature(question, scope))

    async def put(
        self,
        scope: CacheScope,
        question: str,
        embedding: Sequence[float],
        payload: str,
        *,
        write_semantic: bool = True,
    ) -> None:
        await self._exact.put(scope, question, payload)
        if write_semantic:
            signature = self.signature(question, scope)
            await self._semantic.put(scope, question, embedding, signature, payload)
