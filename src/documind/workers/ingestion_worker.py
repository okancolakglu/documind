"""Ingestion worker: a Postgres-backed job queue consumer (ADR-0001).

Run with ``python -m documind.workers.ingestion_worker``. Any number of workers may run: claims
use ``FOR UPDATE SKIP LOCKED``, so two workers never take the same job.

One iteration (``run_once``):

1. **Reclaim** RUNNING jobs whose lease expired (their worker crashed) back to QUEUED, or to
   FAILED when no attempts are left (poison pill).
2. **Claim** one due QUEUED job (``attempts + 1``).
3. **Process** it while a heartbeat renews the lease. The final swap is fenced on
   ``locked_by``, so a worker that lost its lease cannot write.
4. On error: permanent errors fail at once; others retry with exponential backoff and jitter
   until ``max_attempts``.

On SIGTERM/SIGINT the current job is finished, then the worker exits (compose gives it 60 s).
"""

from __future__ import annotations

import os
import random
import signal
import socket
import sys
import uuid
from typing import Protocol

import anyio
import anyio.to_thread
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.config import Settings, get_settings
from documind.core.errors import LeaseLostError, PermanentIngestionError
from documind.core.logging import configure_logging, get_logger
from documind.db.migrations import read_head_revision
from documind.db.session import create_engine, create_session_factory
from documind.domain.entities import ClaimedJob
from documind.providers.factory import build_providers
from documind.repositories import document_repo, job_repo
from documind.services.ingestion.backoff import retry_delay
from documind.services.ingestion.pipeline import IngestionPipeline
from documind.services.readiness import ReadinessCheckError, verify_schema_revision

logger = get_logger(__name__)

_MAX_ERROR_CHARS = 2000


class JobProcessor(Protocol):
    async def process(self, job: ClaimedJob) -> object: ...


def new_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


def describe_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]


class IngestionWorker:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        processor: JobProcessor,
        *,
        worker_id: str | None = None,
        lease_seconds: float,
        backoff_base_seconds: float,
        backoff_max_seconds: float,
        poll_interval_seconds: float,
        heartbeat_interval_seconds: float | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._sessions = session_factory
        self._processor = processor
        self.worker_id = worker_id or new_worker_id()
        self._lease_seconds = lease_seconds
        self._backoff_base = backoff_base_seconds
        self._backoff_max = backoff_max_seconds
        self._poll_interval = poll_interval_seconds
        self._heartbeat_interval = heartbeat_interval_seconds or lease_seconds / 3
        self._rng = rng or random.Random()  # noqa: S311 - jitter, not cryptography

    async def reclaim_expired(self) -> int:
        async with self._sessions() as session, session.begin():
            reclaimed = await job_repo.reclaim_expired(session, lease_seconds=self._lease_seconds)
            for job in reclaimed:
                if job.status == "FAILED":
                    await document_repo.mark_failed_unless_ready(
                        session, job.document_id, job.last_error
                    )
                else:
                    await document_repo.mark_pending_if_processing(session, job.document_id)
        for job in reclaimed:
            logger.warning("job_lease_expired", job_id=job.id, new_status=job.status)
        return len(reclaimed)

    async def claim(self) -> ClaimedJob | None:
        async with self._sessions() as session, session.begin():
            job = await job_repo.claim(session, self.worker_id)
            if job is not None:
                await document_repo.mark_processing_if_pending(session, job.document_id)
            return job

    async def run_once(self) -> bool:
        """Reclaim, then claim and process at most one job. Returns True if one was claimed."""
        await self.reclaim_expired()
        job = await self.claim()
        if job is None:
            return False
        log = logger.bind(job_id=job.id, document_id=str(job.document_id), attempt=job.attempts)
        log.info("job_claimed")
        try:
            result = await self._process_with_heartbeat(job)
        except LeaseLostError:
            log.warning("job_lease_lost")  # the new owner is responsible now; write nothing
        except PermanentIngestionError as exc:
            log.warning("job_failed_permanently", error=str(exc))
            await self._fail(job, describe_error(exc))
        except Exception as exc:
            await self._retry_or_fail(job, exc)
        else:
            log.info("job_finished", result=repr(result))
        return True

    async def run_until_idle(self, stop: anyio.Event) -> int:
        """Process jobs until none can be claimed, then return how many were processed.

        The batch mode of the compose ``worker-ml`` job (scaled to zero between ingestions).
        A job waiting for its backoff (``run_after`` in the future) is not claimable, so it
        stays queued for the next run; so does a job whose lease is still held elsewhere.
        """
        logger.info("worker_started", worker_id=self.worker_id, mode="until_idle")
        processed = 0
        while not stop.is_set() and await self.run_once():
            processed += 1
        logger.info("worker_idle_exit", worker_id=self.worker_id, processed=processed)
        return processed

    async def run_forever(self, stop: anyio.Event) -> None:
        logger.info("worker_started", worker_id=self.worker_id)
        while not stop.is_set():
            try:
                worked = await self.run_once()
            except Exception:
                logger.exception("worker_iteration_failed")  # e.g. database briefly down
                worked = False
            if not worked:
                with anyio.move_on_after(self._poll_interval):
                    await stop.wait()
        logger.info("worker_stopped", worker_id=self.worker_id)

    async def _process_with_heartbeat(self, job: ClaimedJob) -> object:
        result: object = None
        error: Exception | None = None
        async with anyio.create_task_group() as tg:
            tg.start_soon(self._heartbeat, job)
            try:
                result = await self._processor.process(job)
            except Exception as exc:
                # Re-raised outside the task group, which would otherwise wrap it in an
                # ExceptionGroup and hide its type from the retry/permanent/lease-lost dispatch.
                error = exc
            finally:
                tg.cancel_scope.cancel()
        if error is not None:
            raise error
        return result

    async def _heartbeat(self, job: ClaimedJob) -> None:
        while True:
            await anyio.sleep(self._heartbeat_interval)
            try:
                async with self._sessions() as session, session.begin():
                    alive = await job_repo.heartbeat(session, job.id, self.worker_id)
            except Exception:
                logger.exception("heartbeat_failed", job_id=job.id)
                continue
            if not alive:
                # Keep going: the fenced swap will refuse to write, which is the real guard.
                logger.warning("heartbeat_lease_lost", job_id=job.id)
                return

    async def _retry_or_fail(self, job: ClaimedJob, exc: Exception) -> None:
        error = describe_error(exc)
        if job.attempts >= job.max_attempts:
            logger.error("job_failed_max_attempts", job_id=job.id, error=error)
            await self._fail(job, error)
            return
        delay = retry_delay(
            job.attempts,
            base_seconds=self._backoff_base,
            max_seconds=self._backoff_max,
            rng=self._rng,
        )
        logger.warning("job_retry_scheduled", job_id=job.id, delay_s=round(delay, 1), error=error)
        async with self._sessions() as session, session.begin():
            if await job_repo.schedule_retry(
                session, job.id, self.worker_id, delay_seconds=delay, error=error
            ):
                await document_repo.mark_pending_if_processing(session, job.document_id)

    async def _fail(self, job: ClaimedJob, error: str) -> None:
        async with self._sessions() as session, session.begin():
            # Lock order: document first, then job (same as the swap and DELETE).
            if await document_repo.get_for_update(session, job.document_id) is None:
                return
            if await job_repo.mark_failed(session, job.id, self.worker_id, error=error):
                await document_repo.mark_failed_unless_ready(session, job.document_id, error)


def _install_signal_handlers(stop: anyio.Event) -> None:
    import asyncio

    loop = asyncio.get_running_loop()

    def request_stop() -> None:
        if not stop.is_set():
            logger.info("shutdown_requested")
            stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, request_stop)
        except NotImplementedError:  # Windows: no add_signal_handler on the event loop
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(request_stop))


async def main(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)
    expected = read_head_revision(settings.alembic_config)
    engine = create_engine(settings)
    sessions = create_session_factory(engine)
    try:
        try:
            # Same check as /ready: never claim jobs against a schema this code does not know.
            await verify_schema_revision(sessions, expected)
        except ReadinessCheckError as exc:
            logger.error("schema_mismatch", error=str(exc), **exc.details)
            return 1
        providers = await anyio.to_thread.run_sync(build_providers, settings)
        try:
            pipeline = IngestionPipeline(
                sessions,
                storage=providers.storage,
                embeddings=providers.embeddings,
                tokenizer=providers.tokenizer,
                target_tokens=settings.chunk_target_tokens,
                overlap_ratio=settings.chunk_overlap_ratio,
            )
            worker = IngestionWorker(
                sessions,
                pipeline,
                lease_seconds=settings.job_lease_seconds,
                backoff_base_seconds=settings.job_backoff_base_seconds,
                backoff_max_seconds=settings.job_backoff_max_seconds,
                poll_interval_seconds=settings.worker_poll_interval_seconds,
            )
            stop = anyio.Event()
            _install_signal_handlers(stop)
            if settings.worker_exit_when_idle:
                await worker.run_until_idle(stop)
            else:
                await worker.run_forever(stop)
        finally:
            await providers.aclose()
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(anyio.run(main))
