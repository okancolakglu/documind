"""``GET /v1/metrics`` response (ADR-0008)."""

from __future__ import annotations

import uuid

from pydantic import BaseModel


class PercentilesOut(BaseModel):
    p50: float | None
    p95: float | None
    p99: float | None


class CacheMetricsOut(BaseModel):
    lookups: int
    exact_hits: int
    semantic_hits: int
    misses: int
    bypassed: int
    exact_hit_rate: float | None
    semantic_hit_rate: float | None
    hit_rate: float | None
    shadow_lookups: int
    shadow_would_hits: int
    shadow_hit_rate: float | None
    signature_blocked: int


class CostMetricsOut(BaseModel):
    total_usd: str
    avg_per_query_usd: str | None  # over queries with a known cost
    unknown_cost_queries: int  # paid model without a price in config/llm_prices.yaml
    llm_calls: int


class LogWriterOut(BaseModel):
    queued: int
    written: int
    dropped: int
    failed: int


class MetricsResponse(BaseModel):
    window: str
    collection_id: uuid.UUID | None
    queries: int
    latency_ms: dict[str, PercentilesOut]
    cache: CacheMetricsOut
    verdicts: dict[str, int]
    refusal_rate: dict[str, float]
    guardrail_blocks: dict[str, int]
    cost: CostMetricsOut
    log_writer: LogWriterOut | None
    notes: list[str]
