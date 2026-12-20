"""The query_logs row (privacy modes, stage columns) and the batching writer (ADR-0008)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from documind.domain.entities import (
    CacheStatus,
    GuardDecision,
    GuardrailVerdict,
    RetrievalMode,
    TokenUsage,
)
from documind.observability.log_writer import BatchWriter
from documind.services.cache.scope import CacheHit, SemanticLookup
from documind.services.metrics import build_report
from documind.services.query_log import BackgroundQueryLogSink, build_row, query_hash
from documind.services.rag_orchestrator import QueryOutcome
from tests.unit.query_support import COLLECTION

OUTCOME = QueryOutcome(
    question="Doğum izni kaç hafta?",
    collection_id=COLLECTION,
    mode=RetrievalMode.HYBRID_RERANK,
    answer="24 hafta",
    answerable=True,
    verdict=GuardrailVerdict.PASSED,
    guard_decision=GuardDecision.PASS,
    cache_status=CacheStatus.MISS,
    llm_called=True,
    llm_model="qwen3.5:4b",
    usage=TokenUsage(prompt_tokens=100, completion_tokens=20),
    language="tr",
    est_cost_usd=Decimal(0),
    timings_ms={
        "input_guard": 0.5,
        "cache_exact": 0.25,
        "embed": 10.0,
        "cache_semantic": 1.25,
        "llm": 900.0,
        "llm_repair": 800.0,
        "output_guard": 2.0,
        "output_guard_repair": 1.0,
        "total": 1800.0,
    },
)


@pytest.mark.parametrize(
    ("mode", "key", "text", "hashed"),
    [
        ("full", None, True, False),
        ("full", b"k", True, True),
        ("hash", b"k", False, True),
        ("off", b"k", False, False),
    ],
)
def test_privacy_modes(mode: Any, key: bytes | None, text: bool, hashed: bool) -> None:
    row = build_row(OUTCOME, request_id="r", mode=mode, hash_key=key)
    assert (row["query_text"] is not None) == text
    assert (row["query_hash"] is not None) == hashed


SHADOW = replace(
    OUTCOME,
    semantic_mode="shadow",
    semantic_lookup=SemanticLookup(
        hit=CacheHit("{}", similarity=0.97, cached_question="Doğum izni toplam kaç hafta?"),
        nearest_similarity=0.97,
        nearest_question="Doğum izni toplam kaç hafta?",
        signature_match=True,
    ),
)


def test_shadow_lookup_columns() -> None:
    row = build_row(SHADOW, request_id="r", mode="full", hash_key=None)
    assert row["semantic_mode"] == "shadow"
    assert row["semantic_would_hit"] is True
    assert row["semantic_nearest_similarity"] == 0.97
    assert row["semantic_signature_match"] is True
    assert row["semantic_matched_query"] == "Doğum izni toplam kaç hafta?"
    assert row["cache_status"] is CacheStatus.MISS


@pytest.mark.parametrize(("mode", "key"), [("hash", b"k"), ("off", b"k")])
def test_the_matched_question_follows_the_privacy_mode(mode: Any, key: bytes) -> None:
    row = build_row(SHADOW, request_id="r", mode=mode, hash_key=key)
    expected = query_hash("Doğum izni toplam kaç hafta?", "tr", key) if mode == "hash" else None
    assert row["semantic_matched_query"] == expected
    assert row["semantic_would_hit"] is True


def test_no_lookup_leaves_the_semantic_columns_empty() -> None:
    row = build_row(OUTCOME, request_id="r", mode="full", hash_key=None)
    assert row["semantic_would_hit"] is None
    assert row["semantic_matched_query"] is None


def test_hash_is_a_keyed_hmac_of_the_normalised_question() -> None:
    value = query_hash("  DOĞUM izni kaç hafta? ", "tr", b"secret")
    expected = hmac.new(b"secret", "doğum izni kaç hafta".encode(), hashlib.sha256).hexdigest()
    assert value == expected
    assert value != hashlib.sha256("doğum izni kaç hafta".encode()).hexdigest()
    assert query_hash("Doğum izni kaç hafta", "tr", b"other") != value


def test_stage_columns_sum_their_stages() -> None:
    row = build_row(OUTCOME, request_id="r", mode="full", hash_key=None)
    assert row["cache_ms"] == 1.5
    assert row["output_guard_ms"] == 3.0
    assert row["llm_ms"] == 900.0
    assert row["llm_repair_ms"] == 800.0
    assert row["rerank_ms"] is None  # did not run
    assert row["total_ms"] == 1800.0
    assert row["timings"]["embed"] == 10.0
    assert row["prompt_tokens"] == 100


async def test_writer_flushes_by_size_and_by_time() -> None:
    batches: list[int] = []

    async def flush(rows: list[dict[str, Any]]) -> None:
        batches.append(len(rows))

    writer = BatchWriter(flush, queue_size=1000, batch_size=50, flush_seconds=0.1)
    writer.start()
    for i in range(120):
        writer.submit({"i": i})
    await asyncio.sleep(0.3)
    assert batches == [50, 50, 20]  # 50 rows, 50 rows, then the 0.1 s deadline
    writer.submit({"i": 999})
    await writer.stop()
    assert batches[-1] == 1
    assert writer.stats.written == 121


async def test_writer_drops_when_full_and_counts_failures() -> None:
    async def failing(rows: list[dict[str, Any]]) -> None:
        raise RuntimeError("database down")

    writer = BatchWriter(failing, queue_size=3, batch_size=10, flush_seconds=0.01)
    accepted = [writer.submit({"i": i}) for i in range(5)]  # not started: the queue fills
    assert accepted == [True, True, True, False, False]
    writer.start()
    await writer.stop()
    stats = writer.stats
    assert (stats.dropped, stats.failed, stats.written) == (2, 3, 0)


async def test_sink_never_raises_and_never_waits() -> None:
    writer = BatchWriter(
        lambda rows: asyncio.sleep(10), queue_size=1, batch_size=1, flush_seconds=1
    )  # type: ignore[arg-type,return-value]
    sink = BackgroundQueryLogSink(writer, mode="full", hash_key=None)
    await asyncio.wait_for(sink.record(OUTCOME), 0.5)
    await asyncio.wait_for(sink.record(OUTCOME), 0.5)  # queue full: dropped, not blocked
    assert writer.stats.dropped == 1


def test_metrics_report_rates() -> None:
    summary: dict[str, Any] = {
        "queries": 10,
        "exact_hits": 2,
        "semantic_hits": 1,
        "misses": 5,
        "bypassed": 2,
        "llm_calls": 5,
        "total_cost_usd": Decimal("0.5"),
        "avg_cost_usd": Decimal("0.05"),
        "unknown_cost_queries": 0,
        "shadow_lookups": 4,
        "shadow_would_hits": 1,
        "signature_blocked": 2,
    }
    for column in ("total_ms", "input_guard_ms", "cache_ms", "embed_ms", "vector_ms",
                   "lexical_ms", "fusion_ms", "rerank_ms", "llm_ms", "llm_repair_ms",
                   "output_guard_ms"):  # fmt: skip
        summary[column] = None
    summary["total_ms"] = [1.0, 2.0, 3.0]
    report = build_report(
        "1h",
        None,
        summary,
        [
            ("PASSED", "pass", 7),
            ("BLOCKED_INPUT", "too_long", 1),
            ("NO_EVIDENCE", "out_of_scope", 2),
        ],
        None,
    )
    assert report.cache["hit_rate"] == 0.375
    assert report.cache["exact_hit_rate"] == 0.25
    assert report.cache["shadow_hit_rate"] == 0.25
    assert report.cache["signature_blocked"] == 2
    assert report.refusal_rate == {"BLOCKED_INPUT": 0.1, "NO_EVIDENCE": 0.2}
    assert report.guardrail_blocks == {"BLOCKED_INPUT:too_long": 1, "NO_EVIDENCE": 2}
    assert report.latency_ms["total_ms"].p95 == 2.0
    assert report.latency_ms["llm_ms"].p50 is None
    assert report.cost["avg_per_query_usd"] == "0.050000"
