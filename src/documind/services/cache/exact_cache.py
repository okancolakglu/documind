"""L1 exact cache (ADR-0006).

Key: ``cache:exact:{coll}:{corpus_ver}:{fingerprint}:{mode}:{lang}:{sha256(normalised question)}``.
Value: the encoded answer, ``SET ... EX ttl``. Normalisation is ``cache_normalize``: NFKC, case
folding in the question's language, collapsed whitespace, no trailing punctuation.
"""

from __future__ import annotations

import hashlib

from redis.asyncio import Redis
from redis.exceptions import RedisError

from documind.domain.cache_keys import cache_normalize
from documind.services.cache.circuit import RedisCircuit
from documind.services.cache.scope import CacheHit, CacheScope

KEY_PREFIX = "cache:exact:"
REDIS_ERRORS = (RedisError, OSError, TimeoutError)


def exact_key(scope: CacheScope, question: str) -> str:
    digest = hashlib.sha256(cache_normalize(question, scope.language).encode("utf-8"))
    return f"{KEY_PREFIX}{scope.key_prefix()}:{digest.hexdigest()}"


class ExactCache:
    def __init__(self, redis: Redis, circuit: RedisCircuit, *, ttl_seconds: int) -> None:
        self._redis = redis
        self._circuit = circuit
        self._ttl = ttl_seconds

    async def get(self, scope: CacheScope, question: str) -> CacheHit | None:
        if not self._circuit.available:
            return None
        try:
            value = await self._redis.get(exact_key(scope, question))
        except REDIS_ERRORS as exc:
            self._circuit.failed("cache_exact_get", exc)
            return None
        self._circuit.succeeded()
        if value is None:
            return None
        return CacheHit(payload=value.decode("utf-8") if isinstance(value, bytes) else str(value))

    async def put(self, scope: CacheScope, question: str, payload: str) -> None:
        if not self._circuit.available:
            return
        try:
            await self._redis.set(exact_key(scope, question), payload, ex=self._ttl)
        except REDIS_ERRORS as exc:
            self._circuit.failed("cache_exact_put", exc)
