"""Per-stage timings for one request (ADR-0008).

    watch = Stopwatch()
    async with watch.stage("vector"):
        ...
    watch.timings_ms  # {"vector": 12.3}

Stages may run concurrently (vector and lexical search): each one measures its own wall time,
so their sum can exceed the request's total. Measure the total as a stage of its own.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager


class Stopwatch:
    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._ms: dict[str, float] = {}

    @asynccontextmanager
    async def stage(self, name: str) -> AsyncIterator[None]:
        """Time the block. A repeated name adds up; a failing block is still recorded."""
        started = self._clock()
        try:
            yield
        finally:
            self._ms[name] = self._ms.get(name, 0.0) + (self._clock() - started) * 1000.0

    @property
    def timings_ms(self) -> dict[str, float]:
        return {name: round(ms, 3) for name, ms in self._ms.items()}
