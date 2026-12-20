"""``GET /v1/metrics``: latency percentiles, cache hit rates, refusals, guardrail blocks and cost
over a time window, computed in Postgres (ADR-0008)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.observability.log_writer import WriterStats
from documind.repositories import query_log_repo

type Window = Literal["15m", "1h", "6h", "24h", "7d"]
WINDOW_SECONDS: dict[str, int] = {
    "15m": 900,
    "1h": 3_600,
    "6h": 21_600,
    "24h": 86_400,
    "7d": 604_800,
}
PASSED = "PASSED"


@dataclass(frozen=True, slots=True)
class Percentiles:
    p50: float | None
    p95: float | None
    p99: float | None


@dataclass(frozen=True, slots=True)
class MetricsReport:
    window: str
    collection_id: uuid.UUID | None
    queries: int
    latency_ms: dict[str, Percentiles]
    cache: dict[str, Any]
    verdicts: dict[str, int]
    refusal_rate: dict[str, float]
    guardrail_blocks: dict[str, int]
    cost: dict[str, Any]
    log_writer: WriterStats | None = None
    notes: list[str] = field(default_factory=list)


def _percentiles(value: Any) -> Percentiles:
    if value is None:
        return Percentiles(None, None, None)
    p50, p95, p99 = (None if v is None else round(float(v), 3) for v in value)
    return Percentiles(p50, p95, p99)


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def build_report(
    window: str,
    collection_id: uuid.UUID | None,
    summary: dict[str, Any],
    verdict_rows: list[tuple[str, str, int]],
    writer: WriterStats | None,
) -> MetricsReport:
    queries = int(summary["queries"])
    exact, semantic = int(summary["exact_hits"]), int(summary["semantic_hits"])
    lookups = exact + semantic + int(summary["misses"])
    verdicts: dict[str, int] = {}
    blocks: dict[str, int] = {}
    for verdict, decision, n in verdict_rows:
        verdicts[verdict] = verdicts.get(verdict, 0) + n
        if verdict != PASSED:
            key = f"{verdict}:{decision}" if verdict == "BLOCKED_INPUT" else verdict
            blocks[key] = blocks.get(key, 0) + n
    refusals = {v: round(n / queries, 4) for v, n in verdicts.items() if v != PASSED and queries}
    total_cost = Decimal(summary["total_cost_usd"] or 0)
    avg = summary["avg_cost_usd"]
    avg_cost = None if avg is None else str(Decimal(avg).quantize(Decimal("0.000001")))
    return MetricsReport(
        window=window,
        collection_id=collection_id,
        queries=queries,
        latency_ms={c: _percentiles(summary[c]) for c in query_log_repo.STAGE_COLUMNS},
        cache={
            "lookups": lookups,
            "exact_hits": exact,
            "semantic_hits": semantic,
            "misses": int(summary["misses"]),
            "bypassed": int(summary["bypassed"]),
            "exact_hit_rate": _rate(exact, lookups),
            "semantic_hit_rate": _rate(semantic, lookups),
            "hit_rate": _rate(exact + semantic, lookups),
            # CACHE_SEMANTIC_MODE=shadow: L2 hits found but not served (ADR-0006).
            "shadow_lookups": int(summary["shadow_lookups"]),
            "shadow_would_hits": int(summary["shadow_would_hits"]),
            "shadow_hit_rate": _rate(
                int(summary["shadow_would_hits"]), int(summary["shadow_lookups"])
            ),
            "signature_blocked": int(summary["signature_blocked"]),
        },
        verdicts=verdicts,
        refusal_rate=refusals,
        guardrail_blocks=blocks,
        cost={
            "total_usd": str(total_cost),
            "avg_per_query_usd": avg_cost,
            "unknown_cost_queries": int(summary["unknown_cost_queries"]),
            "llm_calls": int(summary["llm_calls"]),
        },
        log_writer=writer,
        notes=[
            "Hit rates are over cache lookups (MISS + EXACT_HIT + SEMANTIC_HIT); BYPASS means the "
            "cache was not consulted (bypass_cache or a blocked input).",
            "log_writer counters are per API process since its start; dropped rows are not in "
            "query_logs.",
            "shadow_hit_rate: L2 lookups in shadow mode that would have been served "
            "(similarity >= CACHE_SIMILARITY_THRESHOLD, same signature) over all shadow "
            "lookups; signature_blocked: the nearest entry was above the current threshold but "
            "its signature differed.",
        ],
    )


class MetricsService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        writer_stats: Callable[[], WriterStats | None],
        *,
        threshold: float,
    ) -> None:
        self._sessions = session_factory
        self._writer_stats = writer_stats
        self._threshold = threshold

    async def report(self, window: Window, collection_id: uuid.UUID | None) -> MetricsReport:
        seconds = WINDOW_SECONDS[window]
        async with self._sessions() as session:
            summary = await query_log_repo.summary(
                session, seconds=seconds, collection_id=collection_id, threshold=self._threshold
            )
            verdicts = await query_log_repo.verdict_counts(
                session, seconds=seconds, collection_id=collection_id
            )
        return build_report(window, collection_id, summary, verdicts, self._writer_stats())
