"""Domain entities and value objects. Pure Python: no framework imports (import-linter enforced)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal


class DocumentStatus(StrEnum):
    """Lifecycle of a document's first ingestion (ADR-0001)."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class JobStatus(StrEnum):
    """Lifecycle of one ingestion job; a retry moves RUNNING back to QUEUED (ADR-0001)."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class CacheStatus(StrEnum):
    """How a query was served with respect to the cache (ADR-0006)."""

    MISS = "MISS"
    EXACT_HIT = "EXACT_HIT"
    SEMANTIC_HIT = "SEMANTIC_HIT"
    BYPASS = "BYPASS"


class RetrievalMode(StrEnum):
    """Retrieval configurations; also the ablation arms A, B, C (ADR-0004, ADR-0008)."""

    VECTOR = "vector"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class GuardDecision(StrEnum):
    """Scope and safety decision about the question itself (ADR-0005).

    ``out_of_scope`` is decided after retrieval, by the evidence gate; the others before it.
    """

    PASS = "pass"  # noqa: S105 - an enum value, not a password
    BLOCKED_INJECTION = "blocked_injection"
    TOO_LONG = "too_long"
    OUT_OF_SCOPE = "out_of_scope"


class GuardrailVerdict(StrEnum):
    """Outcome of one query through every guardrail; logged per request (ADR-0005, ADR-0008)."""

    PASSED = "PASSED"
    BLOCKED_INPUT = "BLOCKED_INPUT"  # input guard: injection or too long
    NO_EVIDENCE = "NO_EVIDENCE"  # evidence gate: the LLM was not called
    NOT_ANSWERABLE = "NOT_ANSWERABLE"  # the LLM said the sources do not answer it
    CITATION_FAILED = "CITATION_FAILED"  # answerable, but no citation survived verification
    SCHEMA_INVALID = "SCHEMA_INVALID"  # no schema-valid output, even after the repair turn
    OUTPUT_LEAK = "OUTPUT_LEAK"  # the answer reproduces the system prompt
    NUMERIC_MISMATCH = "NUMERIC_MISMATCH"  # a number not in the cited sources, after one repair


type ChatRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: ChatRole
    content: str


@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0 or self.completion_tokens < 0:
            msg = "token counts must be non-negative"
            raise ValueError(msg)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class LLMResult[T]:
    """A validated structured LLM output plus the accounting data observability needs."""

    value: T
    model: str
    usage: TokenUsage
    latency_ms: float


# --------------------------------------------------------------------------- ingestion


class DocumentType(StrEnum):
    PDF = "pdf"
    MARKDOWN = "markdown"

    @property
    def mime_type(self) -> str:
        return {DocumentType.PDF: "application/pdf", DocumentType.MARKDOWN: "text/markdown"}[self]

    @property
    def extension(self) -> str:
        return {DocumentType.PDF: ".pdf", DocumentType.MARKDOWN: ".md"}[self]


@dataclass(frozen=True, slots=True)
class TextBlock:
    """One unit of parsed text: a heading or a paragraph.

    ``page`` is 1-based. ``page_end`` is set only when a paragraph continues on a later page.
    """

    text: str
    page: int
    heading_level: int | None = None
    page_end: int | None = None

    @property
    def last_page(self) -> int:
        return self.page_end if self.page_end is not None else self.page

    @property
    def is_heading(self) -> bool:
        return self.heading_level is not None


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    page_count: int
    blocks: tuple[TextBlock, ...]


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """A chunk before embedding. ``content`` is stored; ``embed_text`` is what gets embedded."""

    index: int
    content: str
    section_path: str | None
    page_start: int
    page_end: int
    token_count: int

    @property
    def embed_text(self) -> str:
        # Contextual chunk header (ADR-0003): the heading chain travels with the text.
        return f"{self.section_path}\n\n{self.content}" if self.section_path else self.content


@dataclass(frozen=True, slots=True)
class ChunkHit:
    """One chunk returned by a search, with that search's own score (cosine similarity for
    vector search, ``ts_rank_cd`` for lexical search)."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    section_path: str | None
    page_start: int
    page_end: int
    score: float

    @property
    def passage(self) -> str:
        """Text given to the reranker: the same contextual header as the embedding."""
        return f"{self.section_path}\n\n{self.content}" if self.section_path else self.content


@dataclass(frozen=True, slots=True)
class ClaimedJob:
    """An ingestion job owned by one worker (``locked_by``) under a lease (ADR-0001)."""

    id: int
    document_id: uuid.UUID
    attempts: int
    max_attempts: int
    locked_by: str
