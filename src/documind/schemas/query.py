"""DTOs of the query path: the LLM's structured output and ``POST /v1/query`` (ADR-0005).

The LLM only ever sees sources as labels ``S1..S5`` and only returns ``source_id`` plus a quote.
Everything a user would trust in a citation (chunk, document name, pages, section) is filled in
on the server from the verified chunk, so the model cannot fabricate it.
"""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from documind.domain.entities import (
    CacheStatus,
    GuardDecision,
    GuardrailVerdict,
    RetrievalMode,
)

type SourceId = Literal["S1", "S2", "S3", "S4", "S5"]
SOURCE_IDS: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5")
# Hard request cap. The configurable MAX_QUERY_CHARS is enforced by the input guard, which turns
# an over-long question into a ``too_long`` verdict instead of a validation error.
REQUEST_QUESTION_MAX_CHARS = 20_000


class LLMCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: SourceId = Field(description="Label of the source the quote is copied from.")
    quote: str = Field(
        description=(
            "Verbatim text copied from that source, in the source's own language. "
            "Never translated or paraphrased."
        )
    )


class LLMAnswer(BaseModel):
    """The structured output requested from every LLM provider."""

    model_config = ConfigDict(extra="forbid")

    answerable: bool = Field(description="True only if the sources contain the answer.")
    answer: str = Field(description="The answer, in the language of the question.")
    citations: list[LLMCitation] = Field(
        description="Verbatim quotes that support the answer; empty when not answerable."
    )


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=REQUEST_QUESTION_MAX_CHARS)
    collection_id: uuid.UUID
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    # Skip the answer cache, reading and writing (cache_status BYPASS); ADR-0006.
    bypass_cache: bool = False


class CitationOut(BaseModel):
    source_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str | None
    page_start: int
    page_end: int
    section_path: str | None
    quote: str


class UsageOut(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class QueryResponse(BaseModel):
    answer: str
    answerable: bool
    citations: list[CitationOut]
    cache_status: CacheStatus
    # SEMANTIC_HIT only: cosine similarity to the cached question.
    cache_similarity: float | None = None
    guardrail_verdict: GuardrailVerdict
    guard_decision: GuardDecision
    retrieval_mode: RetrievalMode
    top_rerank_score: float | None
    dropped_citations: int
    # Numbers of the answer not found in its cited sources (set with NUMERIC_MISMATCH).
    unsupported_numbers: list[str] = []
    numeric_repair_attempted: bool = False
    llm_called: bool
    timings: dict[str, float]
    usage: UsageOut | None
    # USD; 0 for cache hits and local models, null when the model has no price (ADR-0008).
    est_cost_usd: Decimal | None = Decimal(0)
    request_id: str | None
