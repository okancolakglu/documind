"""ORM models for every table in docs/architecture.md section 7.

The schema itself is created by the hand-written Alembic migration. These models mirror it, and
the integration drift test keeps the two in sync.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Numeric,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import (
    ARRAY,
    CHAR,
    JSONB,
    REAL,
    REGCONFIG,
    TIMESTAMP,
    TSVECTOR,
    UUID,
)
from sqlalchemy.orm import Mapped, mapped_column

from documind.core.config import get_settings
from documind.domain.entities import CacheStatus, DocumentStatus, JobStatus
from documind.models.base import Base, cache_status_enum, document_status_enum, job_status_enum

# The column dimension comes from settings, like in the migration. A different dimension needs
# a new migration and a re-index (docs/architecture.md section 7.2).
EMBEDDING_DIM = get_settings().embedding_dim

# Built from the application-folded columns (migration 0002, ADR-0011).
TSV_EXPRESSION = (
    "setweight(to_tsvector(ts_config, coalesce(search_section, '')), 'A') || "
    "setweight(to_tsvector(ts_config, search_text), 'B')"
)


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )


def _created_at() -> Mapped[datetime]:
    return mapped_column(TIMESTAMP(timezone=True), server_default=func.now())


class Collection(Base):
    __tablename__ = "collections"

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(Text, unique=True)
    ts_config: Mapped[str] = mapped_column(REGCONFIG, server_default=text("'simple'"))
    corpus_version: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    # Lower-case regexes matched against folded paragraph starts (migration 0003, ADR-0003).
    structural_markers: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default=text("'{}'::text[]")
    )
    created_at: Mapped[datetime] = _created_at()


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("collection_id", "content_sha256", name="uq_documents_collection_sha"),
        UniqueConstraint("collection_id", "filename", name="uq_documents_collection_filename"),
        Index("ix_documents_collection_status", "collection_id", "status"),
        Index("ix_documents_collection_created", "collection_id", "created_at", "id"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    collection_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("collections.id", ondelete="CASCADE")
    )
    filename: Mapped[str] = mapped_column(Text)
    mime_type: Mapped[str] = mapped_column(Text)
    storage_uri: Mapped[str] = mapped_column(Text)
    content_sha256: Mapped[str] = mapped_column(CHAR(64))
    status: Mapped[DocumentStatus] = mapped_column(
        document_status_enum, server_default=text("'PENDING'")
    )
    version: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    page_count: Mapped[int | None] = mapped_column(Integer)
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    processed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        Index(
            "ix_ingestion_jobs_queued_run_after",
            "run_after",
            postgresql_where=text("status = 'QUEUED'"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE")
    )
    status: Mapped[JobStatus] = mapped_column(job_status_enum, server_default=text("'QUEUED'"))
    attempts: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, server_default=text("5"))
    run_after: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=func.now())
    locked_by: Mapped[str | None] = mapped_column(Text)
    locked_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _created_at()


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_index"),
        CheckConstraint("page_start >= 1 AND page_end >= page_start", name="page_range"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_tsv_gin", "tsv", postgresql_using="gin"),
        Index("ix_chunks_collection", "collection_id"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE")
    )
    # Deliberate denormalisation (no FK): the hot path filters on collection without a JOIN.
    collection_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True))
    chunk_index: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    section_path: Mapped[str | None] = mapped_column(Text)
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    token_count: Mapped[int] = mapped_column(Integer)
    embedding_model: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    ts_config: Mapped[str] = mapped_column(REGCONFIG)
    # fold_case() of section_path / content, written by the application (ADR-0011).
    search_section: Mapped[str | None] = mapped_column(Text)
    search_text: Mapped[str] = mapped_column(Text)
    tsv: Mapped[str] = mapped_column(TSVECTOR, Computed(TSV_EXPRESSION, persisted=True))
    # `metadata` is reserved by SQLAlchemy's declarative API, hence the attribute name.
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, server_default=text("'{}'::jsonb")
    )


class QueryLog(Base):
    __tablename__ = "query_logs"
    __table_args__ = (
        Index("ix_query_logs_created_brin", "created_at", postgresql_using="brin"),
        Index("ix_query_logs_collection_created", "collection_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    request_id: Mapped[str] = mapped_column(Text)
    collection_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("collections.id", ondelete="SET NULL")
    )
    embed_ms: Mapped[float | None] = mapped_column(REAL)
    vector_ms: Mapped[float | None] = mapped_column(REAL)
    lexical_ms: Mapped[float | None] = mapped_column(REAL)
    fusion_ms: Mapped[float | None] = mapped_column(REAL)
    rerank_ms: Mapped[float | None] = mapped_column(REAL)
    llm_ms: Mapped[float | None] = mapped_column(REAL)
    total_ms: Mapped[float] = mapped_column(REAL)
    llm_model: Mapped[str | None] = mapped_column(Text)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    est_cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 6))
    top_rerank_score: Mapped[float | None] = mapped_column(REAL)
    retrieved_chunk_ids: Mapped[list[uuid.UUID] | None] = mapped_column(ARRAY(UUID(as_uuid=True)))
    cache_status: Mapped[CacheStatus] = mapped_column(cache_status_enum)
    guardrail_verdict: Mapped[str] = mapped_column(Text)
    answerable: Mapped[bool | None] = mapped_column(Boolean)
    retrieval_mode: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = _created_at()
    # Phase 5 (migration 0004)
    query_text: Mapped[str | None] = mapped_column(Text)  # QUERY_LOG_MODE=full
    query_hash: Mapped[str | None] = mapped_column(Text)  # HMAC-SHA256, full or hash
    query_language: Mapped[str | None] = mapped_column(Text)
    guard_decision: Mapped[str | None] = mapped_column(Text)
    input_guard_ms: Mapped[float | None] = mapped_column(REAL)
    cache_ms: Mapped[float | None] = mapped_column(REAL)
    output_guard_ms: Mapped[float | None] = mapped_column(REAL)
    llm_repair_ms: Mapped[float | None] = mapped_column(REAL)
    timings: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    answer_fingerprint: Mapped[str | None] = mapped_column(Text)
    corpus_version: Mapped[int | None] = mapped_column(BigInteger)
    cache_similarity: Mapped[float | None] = mapped_column(REAL)
    numeric_repair_attempted: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    # L2 lookup (CACHE_SEMANTIC_MODE shadow | on); NULL when no lookup ran.
    semantic_mode: Mapped[str | None] = mapped_column(Text)
    semantic_would_hit: Mapped[bool | None] = mapped_column(Boolean)
    semantic_nearest_similarity: Mapped[float | None] = mapped_column(REAL)
    semantic_signature_match: Mapped[bool | None] = mapped_column(Boolean)
    semantic_matched_query: Mapped[str | None] = mapped_column(Text)  # text (full) or HMAC (hash)


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[uuid.UUID] = _uuid_pk()
    git_sha: Mapped[str] = mapped_column(Text)
    dataset_version: Mapped[str] = mapped_column(Text)
    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = _created_at()
