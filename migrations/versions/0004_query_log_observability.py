"""query_logs for Phase 5: privacy-aware query text, cache and guard fields, all stage timings.

* ``query_text`` / ``query_hash``: filled according to QUERY_LOG_MODE (full | hash | off).
* ``timings``: every stage of the request as JSON; the hot stages also have columns, so
  /v1/metrics computes their percentiles without JSON extraction.
* ``semantic_*``: the L2 lookup of the request (CACHE_SEMANTIC_MODE shadow or on): would it
  have hit, the nearest cached question's similarity, whether its signature matched, and that
  question (privacy as ``query_text``/``query_hash``). Shadow mode collects this without
  serving a cached answer (ADR-0006).
* ``(collection_id, created_at)``: /v1/metrics filters by collection; BRIN alone covers time.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-20
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = (
    ("query_text", "text"),
    ("query_hash", "text"),
    ("query_language", "text"),
    ("guard_decision", "text"),
    ("input_guard_ms", "real"),
    ("cache_ms", "real"),
    ("output_guard_ms", "real"),
    ("llm_repair_ms", "real"),
    ("timings", "jsonb"),
    ("answer_fingerprint", "text"),
    ("corpus_version", "bigint"),
    ("cache_similarity", "real"),
    ("numeric_repair_attempted", "boolean NOT NULL DEFAULT false"),
    ("semantic_mode", "text"),
    ("semantic_would_hit", "boolean"),
    ("semantic_nearest_similarity", "real"),
    ("semantic_signature_match", "boolean"),
    ("semantic_matched_query", "text"),
)


def upgrade() -> None:
    for name, ddl in COLUMNS:
        op.execute(f"ALTER TABLE query_logs ADD COLUMN {name} {ddl}")
    op.execute(
        "CREATE INDEX ix_query_logs_collection_created ON query_logs (collection_id, created_at)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX ix_query_logs_collection_created")
    for name, _ in reversed(COLUMNS):
        op.execute(f"ALTER TABLE query_logs DROP COLUMN {name}")
