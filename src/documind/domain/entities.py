"""Domain entities and value objects. Pure Python: no framework imports (import-linter enforced)."""

from __future__ import annotations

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
