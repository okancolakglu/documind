"""``POST /v1/query``: a grounded answer with verified citations (ADR-0005)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from documind.api.deps import OrchestratorDep
from documind.api.errors import request_id_of
from documind.api.security import require_cache_bypass_permission
from documind.schemas.query import CitationOut, QueryRequest, QueryResponse, UsageOut
from documind.services.rag_orchestrator import QueryOutcome

router = APIRouter(prefix="/v1/query", tags=["query"])


# bypass_cache needs an admin key (ADR-0015 addendum); checked before anything runs.
@router.post("", dependencies=[Depends(require_cache_bypass_permission)])
async def query(
    body: QueryRequest, orchestrator: OrchestratorDep, request: Request
) -> QueryResponse:
    outcome = await orchestrator.answer(
        body.question, body.collection_id, body.mode, bypass_cache=body.bypass_cache
    )
    return to_response(outcome, request_id_of(request))


def to_response(outcome: QueryOutcome, request_id: str | None) -> QueryResponse:
    usage = (
        UsageOut(
            model=outcome.llm_model or "",
            prompt_tokens=outcome.usage.prompt_tokens,
            completion_tokens=outcome.usage.completion_tokens,
            total_tokens=outcome.usage.total_tokens,
        )
        if outcome.usage is not None
        else None
    )
    return QueryResponse(
        answer=outcome.answer,
        answerable=outcome.answerable,
        citations=[
            CitationOut(
                source_id=c.source_id,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_name=c.document_name,
                page_start=c.page_start,
                page_end=c.page_end,
                section_path=c.section_path,
                quote=c.quote,
            )
            for c in outcome.citations
        ],
        cache_status=outcome.cache_status,
        cache_similarity=outcome.cache_similarity,
        guardrail_verdict=outcome.verdict,
        guard_decision=outcome.guard_decision,
        retrieval_mode=outcome.mode,
        top_rerank_score=outcome.top_rerank_score,
        dropped_citations=len(outcome.dropped),
        unsupported_numbers=list(outcome.unsupported_numbers),
        numeric_repair_attempted=outcome.numeric_repair_attempted,
        llm_called=outcome.llm_called,
        timings=outcome.timings_ms,
        usage=usage,
        est_cost_usd=outcome.est_cost_usd,
        request_id=request_id,
    )
