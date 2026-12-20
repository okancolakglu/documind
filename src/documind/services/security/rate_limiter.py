"""Fixed-window rate limiting: Redis ``INCR`` + ``EXPIRE``, with an in-process fallback
(ADR-0015).

Key: ``rl:{client}:{window_start}``. The first ``INCR`` of a window sets ``EXPIRE`` (window + 1 s
slack), so a counter never outlives its window and every key has a TTL (the Redis eviction
policy is ``volatile-lru``).

Redis being down does **not** turn rate limiting off. The limiter falls back to an in-memory
fixed window per process ("degraded mode"). Rate limiting is a cost control: every accepted query
can reach a paid LLM, so a Redis outage must not open an unlimited path to the LLM bill. The
fallback is per process, so with N API processes the effective limit is up to N times the
configured one: looser, but bounded.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from redis.asyncio import Redis

from documind.core.logging import get_logger
from documind.services.cache.circuit import RedisCircuit
from documind.services.cache.exact_cache import REDIS_ERRORS

logger = get_logger(__name__)

KEY_PREFIX = "rl:"
FALLBACK_MAX_CLIENTS = 10_000  # bounds the in-memory table


@dataclass(frozen=True, slots=True)
class RateDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int
    degraded: bool = False  # decided by the in-process fallback


class InMemoryFixedWindow:
    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._counts: dict[tuple[str, int], int] = {}

    def hit(self, client: str, *, limit: int, window_seconds: int) -> RateDecision:
        now = self._clock()
        window = int(now // window_seconds)
        if len(self._counts) > FALLBACK_MAX_CLIENTS:
            self._counts = {k: v for k, v in self._counts.items() if k[1] == window}
        key = (client, window)
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        return _decision(count, limit, window, window_seconds, now, degraded=True)


def _decision(
    count: int, limit: int, window: int, window_seconds: int, now: float, *, degraded: bool
) -> RateDecision:
    retry_after = max(1, int((window + 1) * window_seconds - now + 0.999))
    return RateDecision(
        allowed=count <= limit,
        limit=limit,
        remaining=max(0, limit - count),
        retry_after_seconds=retry_after,
        degraded=degraded,
    )


class RateLimiter:
    def __init__(
        self,
        redis: Redis,
        circuit: RedisCircuit,
        *,
        limit: int,
        window_seconds: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis
        self._circuit = circuit
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._fallback = InMemoryFixedWindow(clock=clock)

    async def hit(self, client: str) -> RateDecision:
        if self._circuit.available:
            now = self._clock()
            window = int(now // self._window)
            key = f"{KEY_PREFIX}{client}:{window}"
            try:
                async with self._redis.pipeline(transaction=True) as pipe:
                    pipe.incr(key)
                    pipe.expire(key, self._window + 1, nx=True)
                    count, _ = await pipe.execute()
            except REDIS_ERRORS as exc:
                self._circuit.failed("rate_limit", exc)
            else:
                self._circuit.succeeded()
                return _decision(int(count), self._limit, window, self._window, now, degraded=False)
        return self._fallback.hit(client, limit=self._limit, window_seconds=self._window)
