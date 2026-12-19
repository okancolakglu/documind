"""The Postgres job queue under concurrency and failure (ADR-0001)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from documind.core.errors import LeaseLostError
from documind.domain.entities import ClaimedJob, DocumentStatus
from tests.integration.ingestion_support import (
    CountingProcessor,
    Env,
    ingestion_env,
    markdown,
    numbered_doc,
)


@pytest.fixture
async def env(isolated_database_url: str, tmp_path: Path) -> AsyncIterator[Env]:
    async with ingestion_env(isolated_database_url, tmp_path) as environment:
        yield environment


async def _collection(env: Env, ts_config: str = "turkish") -> object:
    collection = await env.collections().create(
        name=f"c-{time.monotonic_ns()}", ts_config=ts_config
    )
    return collection.id


async def test_twenty_jobs_three_workers_each_processed_exactly_once(env: Env) -> None:
    collection_id = await _collection(env)
    documents = [
        (await env.upload(collection_id, f"doc{n}.md", numbered_doc(n))).document.id
        for n in range(20)
    ]

    processor = CountingProcessor(env.pipeline(), delay_seconds=0.05)
    engines = [create_async_engine(env.url, pool_size=3) for _ in range(3)]
    workers = [
        env.worker(
            processor,
            worker_id=f"worker-{i}",
            sessions=async_sessionmaker(engine, expire_on_commit=False),
        )
        for i, engine in enumerate(engines)
    ]
    stop = anyio.Event()

    async def monitor() -> None:
        with anyio.fail_after(60):
            while await env.scalar(  # noqa: ASYNC110 - polling database state
                "SELECT count(*) FROM ingestion_jobs WHERE status <> 'SUCCEEDED'"
            ):
                await anyio.sleep(0.05)
        stop.set()

    started = time.perf_counter()
    try:
        async with anyio.create_task_group() as tg:
            for worker in workers:
                tg.start_soon(worker.run_forever, stop)
            tg.start_soon(monitor)
    finally:
        for engine in engines:
            await engine.dispose()
    elapsed = time.perf_counter() - started

    jobs = await env.rows("SELECT document_id, status::text, attempts FROM ingestion_jobs")
    statuses = await env.rows("SELECT status::text, count(*) FROM documents GROUP BY 1")
    assert len(jobs) == 20
    assert all(status == "SUCCEEDED" and attempts == 1 for _, status, attempts in jobs)
    assert sorted(processor.calls) == sorted(documents)
    assert set(processor.calls.values()) == {1}
    assert statuses == [("READY", 20)]
    corpus_version = await env.scalar(
        "SELECT corpus_version FROM collections WHERE id = :id", id=collection_id
    )
    assert corpus_version == 20  # one bump per swap, none lost to races
    print(
        f"\n[concurrency] jobs=20 workers=3 elapsed={elapsed:.2f}s "
        f"processed_once={sum(1 for c in processor.calls.values() if c == 1)}/20 "
        f"attempts={{1: {sum(1 for *_, a in jobs if a == 1)}}} documents_ready=20 "
        f"corpus_version={corpus_version}"
    )


async def test_expired_lease_is_reclaimed_by_another_worker(env: Env) -> None:
    collection_id = await _collection(env)
    document_id = (await env.upload(collection_id, "a.md", markdown("A", "Metin."))).document.id

    crashed = env.worker(worker_id="crashed-worker")
    job = await crashed.claim()  # claims, then "dies" without heartbeat or result
    assert job is not None
    assert (
        await env.scalar("SELECT status::text FROM documents WHERE id = :id", id=document_id)
        == "PROCESSING"
    )
    await env.expire_leases()

    survivor = env.worker(worker_id="survivor")
    assert await survivor.run_once() is True

    row = (await env.rows("SELECT status::text, attempts, locked_by FROM ingestion_jobs"))[0]
    assert tuple(row) == ("SUCCEEDED", 2, None)
    assert (
        await env.scalar("SELECT status::text FROM documents WHERE id = :id", id=document_id)
        == "READY"
    )
    print(
        f"\n[lease] crashed-worker claimed job {job.id} (attempt 1); lease expired; "
        f"survivor reclaimed and finished it: {tuple(row)}"
    )


async def test_zombie_worker_cannot_swap_after_losing_its_lease(env: Env) -> None:
    collection_id = await _collection(env)
    document_id = (await env.upload(collection_id, "a.md", markdown("A", "Metin."))).document.id
    zombie = env.worker(worker_id="zombie")
    zombie_job = await zombie.claim()
    assert zombie_job is not None
    await env.expire_leases()

    owner = env.worker(worker_id="new-owner")
    await owner.reclaim_expired()
    owner_job = await owner.claim()
    assert owner_job is not None
    assert owner_job.id == zombie_job.id

    # The zombie wakes up and finishes its (complete, correct) work: the fence refuses it.
    with pytest.raises(LeaseLostError):
        await env.pipeline().process(zombie_job)
    async with env.sessions() as session:
        from documind.repositories import job_repo

        assert await job_repo.heartbeat(session, zombie_job.id, "zombie") is False
    assert await env.scalar("SELECT count(*) FROM chunks") == 0
    assert await env.scalar("SELECT corpus_version FROM collections") == 0
    row = (await env.rows("SELECT status::text, locked_by FROM ingestion_jobs"))[0]
    assert tuple(row) == ("RUNNING", "new-owner")

    await env.pipeline().process(owner_job)
    assert (
        await env.scalar("SELECT status::text FROM documents WHERE id = :id", id=document_id)
        == "READY"
    )
    print(
        "\n[fencing] zombie swap -> LeaseLostError, chunks=0, corpus_version=0, "
        "job still RUNNING by new-owner; new-owner swap -> READY"
    )


async def test_poison_pill_fails_after_max_attempts_on_reclaim(env: Env) -> None:
    collection_id = await _collection(env)
    document_id = (
        await env.upload(collection_id, "poison.md", markdown("P", "Metin."), max_attempts=2)
    ).document.id
    history: list[tuple[str, int]] = []
    for attempt in (1, 2):
        worker = env.worker(worker_id=f"crash-{attempt}")
        await worker.reclaim_expired()
        job = await worker.claim()  # the job kills its worker every time
        assert job is not None
        assert job.attempts == attempt
        await env.expire_leases()
        row = (await env.rows("SELECT status::text, attempts FROM ingestion_jobs"))[0]
        history.append(tuple(row))

    reclaimed = await env.worker(worker_id="janitor").reclaim_expired()
    assert reclaimed == 1
    job_row = (await env.rows("SELECT status::text, attempts, last_error FROM ingestion_jobs"))[0]
    doc_row = (
        await env.rows(
            "SELECT status::text, error_message FROM documents WHERE id = :id", id=document_id
        )
    )[0]
    assert job_row[0] == "FAILED"
    assert job_row[1] == 2
    assert "lease expired" in job_row[2]
    assert doc_row[0] == "FAILED"
    assert "lease expired" in doc_row[1]
    # A FAILED job is never claimed again.
    assert await env.worker(worker_id="later").run_once() is False
    print(
        f"\n[poison pill] attempts={history} -> reclaim: job={job_row[0]} "
        f"doc={doc_row[0]} error={job_row[2]!r}"
    )


async def test_poison_pill_during_reindex_keeps_document_ready(env: Env) -> None:
    collection_id = await _collection(env)
    await env.upload(collection_id, "a.md", markdown("A", "Birinci sürüm."), max_attempts=1)
    await env.worker(worker_id="w").run_once()
    await env.upload(collection_id, "a.md", markdown("A", "İkinci sürüm."), max_attempts=1)
    assert await env.worker(worker_id="crash").claim() is not None
    await env.expire_leases()
    await env.worker(worker_id="janitor").reclaim_expired()

    assert await env.scalar("SELECT status::text FROM documents") == "READY"
    assert (
        await env.scalar("SELECT status::text FROM ingestion_jobs ORDER BY id DESC LIMIT 1")
        == "FAILED"
    )
    assert "Birinci" in await env.scalar("SELECT content FROM chunks")


class AlwaysFails:
    async def process(self, job: ClaimedJob) -> object:
        raise RuntimeError("embedding service unavailable")


async def test_transient_errors_retry_with_backoff_then_fail(env: Env) -> None:
    collection_id = await _collection(env)
    document_id = (
        await env.upload(collection_id, "a.md", markdown("A", "Metin."), max_attempts=3)
    ).document.id
    worker = env.worker(AlwaysFails(), worker_id="w")

    assert await worker.run_once() is True
    job = (
        await env.rows(
            "SELECT status::text, attempts, run_after > now(), last_error FROM ingestion_jobs"
        )
    )[0]
    assert tuple(job[:3]) == ("QUEUED", 1, True)
    assert "RuntimeError: embedding service unavailable" in job[3]
    assert await env.scalar("SELECT status::text FROM documents") == "PENDING"

    trail = [tuple(job[:2])]
    with anyio.fail_after(10):
        while await env.scalar("SELECT status::text FROM ingestion_jobs") != "FAILED":
            if not await worker.run_once():
                await anyio.sleep(0.02)  # wait for run_after
            trail.append(
                tuple((await env.rows("SELECT status::text, attempts FROM ingestion_jobs"))[0])
            )

    assert await env.scalar("SELECT attempts FROM ingestion_jobs") == 3
    doc = (
        await env.rows(
            "SELECT status::text, error_message FROM documents WHERE id = :id", id=document_id
        )
    )[0]
    assert doc[0] == DocumentStatus.FAILED.value
    assert "embedding service unavailable" in doc[1]
    print(
        f"\n[retry] {[t for i, t in enumerate(trail) if i == 0 or t != trail[i - 1]]} "
        "-> document FAILED"
    )


async def test_permanent_error_fails_without_retry(env: Env) -> None:
    collection_id = await _collection(env)
    await env.upload(collection_id, "broken.pdf", b"%PDF-1.7 not really a pdf")
    assert await env.worker(worker_id="w").run_once() is True
    row = (await env.rows("SELECT status::text, attempts, last_error FROM ingestion_jobs"))[0]
    assert row[0] == "FAILED"
    assert row[1] == 1
    assert "PermanentIngestionError" in row[2]
    assert await env.scalar("SELECT status::text FROM documents") == "FAILED"
