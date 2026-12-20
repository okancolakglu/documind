"""Bounded, batching background writer for log rows (ADR-0008).

``submit`` never blocks and never raises: a request hands its row over and returns. One writer
task per process collects rows and flushes a batch when it has ``batch_size`` rows or the first
row of the batch is ``flush_seconds`` old, whichever comes first. When the queue is full the row
is dropped and counted (``dropped``, shown in /v1/metrics), so a slow or unavailable database
costs observability, never latency or memory. ``stop`` flushes what is queued.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from documind.core.logging import get_logger

logger = get_logger(__name__)

type Row = dict[str, Any]
type FlushFunction = Callable[[list[Row]], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class WriterStats:
    queued: int
    written: int
    dropped: int
    failed: int


_STOP = object()


class BatchWriter:
    def __init__(
        self,
        flush: FlushFunction,
        *,
        queue_size: int,
        batch_size: int,
        flush_seconds: float,
        name: str = "query_logs",
    ) -> None:
        self._flush = flush
        self._queue_size = queue_size
        self._batch_size = batch_size
        self._flush_seconds = flush_seconds
        self._name = name
        # Unbounded internally so the stop sentinel always fits; the bound is enforced in submit.
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._written = 0
        self._dropped = 0
        self._failed = 0

    @property
    def stats(self) -> WriterStats:
        return WriterStats(self._queue.qsize(), self._written, self._dropped, self._failed)

    def submit(self, row: Row) -> bool:
        if self._queue.qsize() >= self._queue_size:
            self._dropped += 1
            if self._dropped == 1 or self._dropped % 100 == 0:
                logger.warning("log_row_dropped", writer=self._name, dropped=self._dropped)
            return False
        self._queue.put_nowait(row)
        return True

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name=f"{self._name}-writer")

    async def stop(self, timeout_seconds: float = 10.0) -> None:
        if self._task is None:
            return
        self._queue.put_nowait(_STOP)
        try:
            await asyncio.wait_for(self._task, timeout_seconds)
        except TimeoutError:
            logger.warning("log_writer_stop_timeout", writer=self._name, queued=self._queue.qsize())
            self._task.cancel()
        self._task = None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        stopping = False
        while not stopping:
            first = await self._queue.get()
            if first is _STOP:
                break
            batch: list[Row] = [first]  # type: ignore[list-item]
            deadline = loop.time() + self._flush_seconds
            while len(batch) < self._batch_size:
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout)
                except TimeoutError:
                    break
                if item is _STOP:
                    stopping = True
                    break
                batch.append(item)  # type: ignore[arg-type]
            await self._write(batch)
        rest = [r for r in self._drain() if r is not _STOP]
        for i in range(0, len(rest), self._batch_size):
            await self._write(rest[i : i + self._batch_size])  # type: ignore[arg-type]

    def _drain(self) -> list[object]:
        items: list[object] = []
        while not self._queue.empty():
            items.append(self._queue.get_nowait())
        return items

    async def _write(self, batch: list[Row]) -> None:
        try:
            await self._flush(batch)
            self._written += len(batch)
        except Exception as exc:
            self._failed += len(batch)
            logger.error(
                "log_batch_failed",
                writer=self._name,
                rows=len(batch),
                error=type(exc).__name__,
                detail=str(exc)[:300],
            )
