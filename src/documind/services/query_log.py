"""The API's ``QueryLogSink``: one ``query_logs`` row per request, written in the background.

``record`` builds the row and hands it to the ``BatchWriter``; it never waits for the database.
The row is written after the response in practice (the writer flushes every second or every
50 rows), and a failure is logged and counted, never shown to the user (ADR-0008).

Privacy (QUERY_LOG_MODE):

* ``full``: the question text is stored (the default, for development and evaluation).
* ``hash``: only HMAC-SHA256(QUERY_LOG_HASH_KEY, normalised question) is stored. A plain SHA-256
  of a short question can be reversed by hashing candidate questions; the keyed hash cannot,
  yet equal questions still group together. Recommended for production.
* ``off``: neither.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.config import QueryLogMode
from documind.core.logging import get_logger
from documind.domain.cache_keys import cache_normalize
from documind.observability.log_writer import BatchWriter, Row
from documind.repositories import query_log_repo
from documind.services.rag_orchestrator import QueryOutcome, StructlogQuerySink

logger = get_logger(__name__)

# timings_ms stage -> query_logs column (several stages may add up to one column).
STAGE_COLUMNS: dict[str, tuple[str, ...]] = {
    "total_ms": ("total",),
    "input_guard_ms": ("input_guard",),
    "cache_ms": ("cache_exact", "cache_semantic"),
    "embed_ms": ("embed",),
    "vector_ms": ("vector",),
    "lexical_ms": ("lexical",),
    "fusion_ms": ("fusion",),
    "rerank_ms": ("rerank",),
    "llm_ms": ("llm",),
    "llm_repair_ms": ("llm_repair",),
    "output_guard_ms": ("output_guard", "output_guard_repair"),
}


def query_hash(question: str, language: str, key: bytes) -> str:
    normalised = cache_normalize(question, "tr" if language == "tr" else "en")
    return hmac.new(key, normalised.encode("utf-8"), hashlib.sha256).hexdigest()


def stage_columns(timings: dict[str, float]) -> dict[str, float | None]:
    columns: dict[str, float | None] = {}
    for column, stages in STAGE_COLUMNS.items():
        present = [timings[s] for s in stages if s in timings]
        columns[column] = round(sum(present), 3) if present else None
    return columns


def build_row(
    outcome: QueryOutcome,
    *,
    request_id: str,
    mode: QueryLogMode,
    hash_key: bytes | None,
) -> Row:
    hashed = (
        query_hash(outcome.question, outcome.language, hash_key)
        if hash_key and mode in ("full", "hash")
        else None
    )
    timings = stage_columns(outcome.timings_ms)
    return {
        "request_id": request_id,
        "collection_id": outcome.collection_id,
        **timings,
        "total_ms": timings["total_ms"] or 0.0,
        "timings": {k: round(v, 3) for k, v in outcome.timings_ms.items()},
        "llm_model": outcome.llm_model,
        "prompt_tokens": outcome.usage.prompt_tokens if outcome.usage else None,
        "completion_tokens": outcome.usage.completion_tokens if outcome.usage else None,
        "est_cost_usd": outcome.est_cost_usd,
        "top_rerank_score": outcome.top_rerank_score,
        "retrieved_chunk_ids": list(outcome.retrieved_chunk_ids) or None,
        "cache_status": outcome.cache_status,
        "cache_similarity": outcome.cache_similarity,
        "guardrail_verdict": outcome.verdict.value,
        "guard_decision": outcome.guard_decision.value,
        "answerable": outcome.answerable,
        "retrieval_mode": outcome.mode.value,
        "query_text": outcome.question if mode == "full" else None,
        "query_hash": hashed,
        "query_language": outcome.language,
        "answer_fingerprint": outcome.answer_fingerprint,
        "corpus_version": outcome.corpus_version,
        "numeric_repair_attempted": outcome.numeric_repair_attempted,
        **semantic_columns(outcome, mode=mode, hash_key=hash_key),
    }


def semantic_columns(
    outcome: QueryOutcome, *, mode: QueryLogMode, hash_key: bytes | None
) -> dict[str, Any]:
    """The L2 lookup of the request. The matched question follows QUERY_LOG_MODE like the
    question itself: text in ``full``, its keyed hash in ``hash``, nothing in ``off``."""
    lookup = outcome.semantic_lookup
    if lookup is None:
        return {
            "semantic_mode": outcome.semantic_mode,
            "semantic_would_hit": None,
            "semantic_nearest_similarity": None,
            "semantic_signature_match": None,
            "semantic_matched_query": None,
        }
    matched = lookup.hit.cached_question if lookup.hit else lookup.nearest_question
    if matched is None or mode == "off":
        logged = None
    elif mode == "full":
        logged = matched
    else:
        logged = query_hash(matched, outcome.language, hash_key) if hash_key else None
    return {
        "semantic_mode": outcome.semantic_mode,
        "semantic_would_hit": lookup.hit is not None,
        "semantic_nearest_similarity": lookup.nearest_similarity,
        "semantic_signature_match": lookup.signature_match,
        "semantic_matched_query": logged,
    }


class BackgroundQueryLogSink:
    """Structured log line now, ``query_logs`` row via the background writer."""

    def __init__(self, writer: BatchWriter, *, mode: QueryLogMode, hash_key: bytes | None) -> None:
        self._writer = writer
        self._mode = mode
        self._hash_key = hash_key
        self._log = StructlogQuerySink()

    async def record(self, outcome: QueryOutcome) -> None:
        await self._log.record(outcome)
        try:
            request_id = str(structlog.contextvars.get_contextvars().get("request_id") or "-")
            row = build_row(
                outcome, request_id=request_id, mode=self._mode, hash_key=self._hash_key
            )
        except Exception as exc:
            logger.error("query_log_row_failed", error=type(exc).__name__, detail=str(exc)[:300])
            return
        self._writer.submit(row)


def postgres_flush(
    session_factory: async_sessionmaker[AsyncSession],
) -> Callable[[list[Row]], Awaitable[None]]:
    """Insert a batch in one transaction. If the batch fails (a row whose collection was
    deleted meanwhile violates the foreign key), rows are retried one by one, so one bad row
    does not lose the batch."""

    async def flush(rows: list[dict[str, Any]]) -> None:
        try:
            async with session_factory() as session, session.begin():
                await query_log_repo.insert_many(session, rows)
            return
        except Exception:
            if len(rows) == 1:
                raise
        failed = 0
        for row in rows:
            try:
                async with session_factory() as session, session.begin():
                    await query_log_repo.insert_many(session, [row])
            except Exception:
                failed += 1
        if failed:
            msg = f"{failed} of {len(rows)} query_logs rows could not be written"
            raise RuntimeError(msg)

    return flush
