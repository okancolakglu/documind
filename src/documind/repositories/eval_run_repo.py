"""SQL for eval_runs: one row per committed evaluation run (ADR-0008, ADR-0016)."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from documind.models import EvalRun


async def insert_run(
    session: AsyncSession,
    *,
    git_sha: str,
    dataset_version: str,
    config: dict[str, Any],
    summary: dict[str, Any],
) -> uuid.UUID:
    result = await session.execute(
        insert(EvalRun)
        .values(git_sha=git_sha, dataset_version=dataset_version, config=config, summary=summary)
        .returning(EvalRun.id)
    )
    return result.scalar_one()


async def latest(session: AsyncSession, limit: int = 10) -> list[EvalRun]:
    rows = await session.execute(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit))
    return list(rows.scalars())
