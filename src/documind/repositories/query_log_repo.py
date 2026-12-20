"""SQL for query_logs: batched inserts and the /v1/metrics aggregates (ADR-0008).

Percentiles are computed in Postgres with ``percentile_cont`` (linear interpolation, the same
definition as numpy's default), over the rows of the window only; NULL stage timings (a stage
that did not run) are ignored by the aggregate.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import insert, text
from sqlalchemy.ext.asyncio import AsyncSession

from documind.models import QueryLog

# Columns with percentiles in /v1/metrics. Fixed names: they are interpolated into the SQL.
STAGE_COLUMNS: tuple[str, ...] = (
    "total_ms",
    "input_guard_ms",
    "cache_ms",
    "embed_ms",
    "vector_ms",
    "lexical_ms",
    "fusion_ms",
    "rerank_ms",
    "llm_ms",
    "llm_repair_ms",
    "output_guard_ms",
)

_WINDOW = """
    created_at >= now() - make_interval(secs => :seconds)
    AND (CAST(:collection_id AS uuid) IS NULL OR collection_id = CAST(:collection_id AS uuid))
"""


async def insert_many(session: AsyncSession, rows: Sequence[dict[str, Any]]) -> None:
    await session.execute(insert(QueryLog), list(rows))


def summary_sql() -> str:
    percentiles = ",\n".join(
        f"percentile_cont(ARRAY[0.5, 0.95, 0.99]) WITHIN GROUP (ORDER BY {c}) AS {c}"
        for c in STAGE_COLUMNS
    )
    return f"""
        SELECT
            count(*) AS queries,
            {percentiles},
            count(*) FILTER (WHERE cache_status = 'EXACT_HIT') AS exact_hits,
            count(*) FILTER (WHERE cache_status = 'SEMANTIC_HIT') AS semantic_hits,
            count(*) FILTER (WHERE cache_status = 'MISS') AS misses,
            count(*) FILTER (WHERE cache_status = 'BYPASS') AS bypassed,
            count(*) FILTER (
                WHERE semantic_mode = 'shadow' AND semantic_would_hit IS NOT NULL
            ) AS shadow_lookups,
            count(*) FILTER (
                WHERE semantic_mode = 'shadow' AND semantic_would_hit
            ) AS shadow_would_hits,
            count(*) FILTER (
                WHERE semantic_would_hit IS FALSE AND semantic_signature_match IS FALSE
                  AND semantic_nearest_similarity >= :threshold
            ) AS signature_blocked,
            count(*) FILTER (WHERE llm_ms IS NOT NULL) AS llm_calls,
            coalesce(sum(est_cost_usd), 0) AS total_cost_usd,
            avg(est_cost_usd) AS avg_cost_usd,
            count(*) FILTER (WHERE est_cost_usd IS NULL) AS unknown_cost_queries
        FROM query_logs
        WHERE {_WINDOW}
    """  # noqa: S608 - only the fixed STAGE_COLUMNS names are interpolated


VERDICT_SQL = f"""
    SELECT guardrail_verdict, coalesce(guard_decision, 'unknown') AS guard_decision,
           count(*) AS n
    FROM query_logs
    WHERE {_WINDOW}
    GROUP BY 1, 2
    ORDER BY 1, 2
"""  # noqa: S608 - no user input is interpolated


async def summary(
    session: AsyncSession,
    *,
    seconds: int,
    collection_id: uuid.UUID | None,
    threshold: float,
) -> dict[str, Any]:
    params = {"seconds": seconds, "collection_id": collection_id, "threshold": threshold}
    row = (await session.execute(text(summary_sql()), params)).mappings().one()
    return dict(row)


async def verdict_counts(
    session: AsyncSession, *, seconds: int, collection_id: uuid.UUID | None
) -> list[tuple[str, str, int]]:
    params = {"seconds": seconds, "collection_id": collection_id}
    rows = (await session.execute(text(VERDICT_SQL), params)).all()
    return [(str(r[0]), str(r[1]), int(r[2])) for r in rows]
