"""Batch mode of the ingestion worker: drain the queue, then exit (compose worker-ml)."""

from __future__ import annotations

import anyio

from documind.workers.ingestion_worker import IngestionWorker


def make_worker(results: list[bool]) -> tuple[IngestionWorker, list[int]]:
    worker = IngestionWorker(
        None,  # type: ignore[arg-type]  # run_once is replaced below; no database is used
        None,  # type: ignore[arg-type]
        lease_seconds=30,
        backoff_base_seconds=1,
        backoff_max_seconds=1,
        poll_interval_seconds=0.01,
    )
    calls: list[int] = []

    async def run_once() -> bool:
        calls.append(len(calls))
        return results[len(calls) - 1]

    worker.run_once = run_once  # type: ignore[method-assign]
    return worker, calls


async def test_run_until_idle_processes_jobs_then_returns() -> None:
    worker, calls = make_worker([True, True, True, False])
    assert await worker.run_until_idle(anyio.Event()) == 3
    assert len(calls) == 4  # three jobs, one empty claim, then exit (no polling)


async def test_run_until_idle_returns_at_once_on_an_empty_queue() -> None:
    worker, calls = make_worker([False])
    assert await worker.run_until_idle(anyio.Event()) == 0
    assert len(calls) == 1


async def test_run_until_idle_honours_a_stop_request() -> None:
    worker, calls = make_worker([True] * 10)
    stop = anyio.Event()
    stop.set()
    assert await worker.run_until_idle(stop) == 0
    assert calls == []


def test_exit_when_idle_is_off_by_default() -> None:
    from documind.core.config import Settings

    assert Settings(_env_file=None).worker_exit_when_idle is False  # type: ignore[call-arg]
