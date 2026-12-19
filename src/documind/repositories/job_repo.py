"""SQL for the ingestion_jobs queue (ADR-0001).

Every state change that a worker makes is **fenced**: it applies only while the row is still
``RUNNING`` and ``locked_by`` is that worker. A worker whose lease expired (and whose job was
reclaimed by someone else) therefore cannot overwrite the new owner's work.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from documind.domain.entities import ClaimedJob
from documind.models import IngestionJob

_CLAIM = text(
    """
    UPDATE ingestion_jobs
    SET status = 'RUNNING', locked_by = :worker, locked_at = now(), attempts = attempts + 1
    WHERE id = (
        SELECT id FROM ingestion_jobs
        WHERE status = 'QUEUED' AND run_after <= now()
        ORDER BY run_after
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    RETURNING id, document_id, attempts, max_attempts, locked_by
    """
)

# Expired leases: back to QUEUED, or FAILED when no attempts are left (poison pill: a job that
# keeps crashing its worker must not be retried forever).
_RECLAIM = text(
    """
    WITH expired AS (
        SELECT id FROM ingestion_jobs
        WHERE status = 'RUNNING' AND locked_at < now() - make_interval(secs => :lease_seconds)
        FOR UPDATE SKIP LOCKED
    )
    UPDATE ingestion_jobs j
    SET status = (CASE WHEN j.attempts >= j.max_attempts THEN 'FAILED' ELSE 'QUEUED' END)
                 ::job_status,
        last_error = 'lease expired after attempt ' || j.attempts
                     || ' (worker ' || coalesce(j.locked_by, '?') || ' stopped responding)',
        locked_by = NULL,
        locked_at = NULL,
        run_after = now()
    FROM expired
    WHERE j.id = expired.id
    RETURNING j.id, j.document_id, j.status::text AS status, j.last_error
    """
)


@dataclass(frozen=True, slots=True)
class ReclaimedJob:
    id: int
    document_id: uuid.UUID
    status: str  # "QUEUED" or "FAILED"
    last_error: str


async def enqueue(session: AsyncSession, document_id: uuid.UUID, *, max_attempts: int) -> int:
    job = IngestionJob(document_id=document_id, max_attempts=max_attempts)
    session.add(job)
    await session.flush()
    return job.id


async def claim(session: AsyncSession, worker_id: str) -> ClaimedJob | None:
    row = (await session.execute(_CLAIM, {"worker": worker_id})).one_or_none()
    if row is None:
        return None
    return ClaimedJob(
        id=row.id,
        document_id=row.document_id,
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        locked_by=row.locked_by,
    )


async def reclaim_expired(session: AsyncSession, *, lease_seconds: float) -> list[ReclaimedJob]:
    rows = (await session.execute(_RECLAIM, {"lease_seconds": lease_seconds})).all()
    return [ReclaimedJob(r.id, r.document_id, r.status, r.last_error) for r in rows]


async def heartbeat(session: AsyncSession, job_id: int, worker_id: str) -> bool:
    result = await session.execute(
        text(
            "UPDATE ingestion_jobs SET locked_at = now() "
            "WHERE id = :id AND locked_by = :worker AND status = 'RUNNING'"
        ),
        {"id": job_id, "worker": worker_id},
    )
    return _affected(result) == 1


async def mark_succeeded(session: AsyncSession, job_id: int, worker_id: str) -> bool:
    result = await session.execute(
        text(
            "UPDATE ingestion_jobs SET status = 'SUCCEEDED', locked_by = NULL, locked_at = NULL, "
            "last_error = NULL WHERE id = :id AND locked_by = :worker AND status = 'RUNNING'"
        ),
        {"id": job_id, "worker": worker_id},
    )
    return _affected(result) == 1


async def schedule_retry(
    session: AsyncSession, job_id: int, worker_id: str, *, delay_seconds: float, error: str
) -> bool:
    result = await session.execute(
        text(
            "UPDATE ingestion_jobs SET status = 'QUEUED', locked_by = NULL, locked_at = NULL, "
            "run_after = now() + make_interval(secs => :delay), last_error = :error "
            "WHERE id = :id AND locked_by = :worker AND status = 'RUNNING'"
        ),
        {"id": job_id, "worker": worker_id, "delay": delay_seconds, "error": error},
    )
    return _affected(result) == 1


async def mark_failed(session: AsyncSession, job_id: int, worker_id: str, *, error: str) -> bool:
    result = await session.execute(
        text(
            "UPDATE ingestion_jobs SET status = 'FAILED', locked_by = NULL, locked_at = NULL, "
            "last_error = :error WHERE id = :id AND locked_by = :worker AND status = 'RUNNING'"
        ),
        {"id": job_id, "worker": worker_id, "error": error},
    )
    return _affected(result) == 1


async def latest_for_document(session: AsyncSession, document_id: uuid.UUID) -> IngestionJob | None:
    return await session.scalar(
        select(IngestionJob)
        .where(IngestionJob.document_id == document_id)
        .order_by(IngestionJob.id.desc())
        .limit(1)
    )


def _affected(result: object) -> int:
    return int(getattr(result, "rowcount", 0))
