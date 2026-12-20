"""A minimal circuit breaker for Redis.

Redis is an accelerator, never a dependency of a correct answer (ADR-0006). After one failed
call, Redis is skipped for ``retry_after`` seconds: the cache reports MISS and rate limiting
falls back to the in-process limiter, without paying a connection timeout on every request and
without one error log line per request.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from documind.core.logging import get_logger

logger = get_logger(__name__)


class RedisCircuit:
    def __init__(
        self, retry_after_seconds: float, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._retry_after = retry_after_seconds
        self._clock = clock
        self._open_until = 0.0

    @property
    def available(self) -> bool:
        return self._clock() >= self._open_until

    def failed(self, operation: str, error: BaseException) -> None:
        was_available = self.available
        self._open_until = self._clock() + self._retry_after
        if was_available:
            logger.warning(
                "redis_unavailable",
                operation=operation,
                error=type(error).__name__,
                detail=str(error)[:200],
                retry_after_seconds=self._retry_after,
            )

    def succeeded(self) -> None:
        self._open_until = 0.0
