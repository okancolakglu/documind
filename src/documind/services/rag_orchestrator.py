"""The query path (architecture.md §5): input guard → retrieve → evidence gate → generate →
output guard → enrich.

Every stage is timed. Each exit is a ``QueryOutcome`` with a ``GuardrailVerdict``; refusals use
the configured not-found or blocked message and never carry citations. The LLM is called at most
once per query (plus the provider's own repair turn): never when the input guard blocks, and
never when the evidence gate finds no usable evidence.

Phase 5 hooks: ``AnswerCache`` (L1/L2 lookup before retrieval, write after a verified answer) and
``QueryLogSink`` (one ``query_logs`` row per request). Phase 4 wires the no-op versions, so the
cache status is always ``BYPASS`` and outcomes go to the structured log only.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.errors import LLMSchemaError, NotFoundError
from documind.core.logging import get_logger
from documind.domain.entities import (
    CacheStatus,
    ChatMessage,
    GuardDecision,
    GuardrailVerdict,
    RetrievalMode,
    TokenUsage,
)
from documind.domain.ports import LLMProvider
from documind.domain.text import looks_turkish
from documind.observability.stopwatch import Stopwatch
from documind.repositories import collection_repo, document_repo
from documind.schemas.query import LLMAnswer
from documind.services.generation.prompt_builder import PromptBuilder
from documind.services.guardrails.citation_verifier import DroppedCitation, VerifiedCitation
from documind.services.guardrails.evidence_gate import evaluate_evidence
from documind.services.guardrails.input_guard import InputGuard
from documind.services.guardrails.output_guard import OutputGuard
from documind.services.retrieval.hybrid import RetrievalResult

logger = get_logger(__name__)


class Retriever(Protocol):
    async def retrieve(
        self, query: str, collection_id: uuid.UUID, mode: RetrievalMode
    ) -> RetrievalResult: ...


class DocumentCatalog(Protocol):
    async def collection_exists(self, collection_id: uuid.UUID) -> bool: ...

    async def document_names(self, document_ids: set[uuid.UUID]) -> dict[uuid.UUID, str]: ...


@dataclass(frozen=True, slots=True)
class EnrichedCitation:
    source_id: str
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str | None
    page_start: int
    page_end: int
    section_path: str | None
    quote: str
    score: float


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    question: str
    collection_id: uuid.UUID
    mode: RetrievalMode
    answer: str
    answerable: bool
    verdict: GuardrailVerdict
    guard_decision: GuardDecision
    cache_status: CacheStatus = CacheStatus.BYPASS
    citations: tuple[EnrichedCitation, ...] = ()
    dropped: tuple[DroppedCitation, ...] = ()
    unsupported_numbers: tuple[str, ...] = ()
    top_rerank_score: float | None = None
    retrieved_chunk_ids: tuple[uuid.UUID, ...] = ()
    llm_called: bool = False
    llm_model: str | None = None
    usage: TokenUsage | None = None
    injection_score: float = 0.0
    injection_rules: tuple[str, ...] = ()
    raw_answer: str | None = None  # the LLM's own text, also when it was refused (eval only)
    numeric_repair_attempted: bool = False  # the output guard's one numeric repair turn ran
    timings_ms: dict[str, float] = field(default_factory=dict)


class AnswerCache(Protocol):
    """Phase 5 (ADR-0006). ``get`` returns a cached outcome or ``None``."""

    async def get(self, collection_id: uuid.UUID, question: str) -> QueryOutcome | None: ...

    async def put(self, outcome: QueryOutcome) -> None: ...


class QueryLogSink(Protocol):
    """Phase 5 (ADR-0008): one ``query_logs`` row per request."""

    async def record(self, outcome: QueryOutcome) -> None: ...


class NullAnswerCache:
    async def get(self, collection_id: uuid.UUID, question: str) -> QueryOutcome | None:
        return None

    async def put(self, outcome: QueryOutcome) -> None:
        return None


class StructlogQuerySink:
    async def record(self, outcome: QueryOutcome) -> None:
        logger.info(
            "query_answered",
            collection_id=str(outcome.collection_id),
            mode=outcome.mode.value,
            verdict=outcome.verdict.value,
            guard_decision=outcome.guard_decision.value,
            cache_status=outcome.cache_status.value,
            answerable=outcome.answerable,
            llm_called=outcome.llm_called,
            llm_model=outcome.llm_model,
            prompt_tokens=outcome.usage.prompt_tokens if outcome.usage else None,
            completion_tokens=outcome.usage.completion_tokens if outcome.usage else None,
            top_rerank_score=outcome.top_rerank_score,
            citations=len(outcome.citations),
            dropped_citations=len(outcome.dropped),
            dropped_reasons=[d.reason for d in outcome.dropped],
            unsupported_numbers=list(outcome.unsupported_numbers),
            numeric_repair_attempted=outcome.numeric_repair_attempted,
            injection_score=outcome.injection_score,
            injection_rules=list(outcome.injection_rules),
            timings_ms=outcome.timings_ms,
        )


class PostgresDocumentCatalog:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = session_factory

    async def collection_exists(self, collection_id: uuid.UUID) -> bool:
        async with self._sessions() as session:
            return await collection_repo.get(session, collection_id) is not None

    async def document_names(self, document_ids: set[uuid.UUID]) -> dict[uuid.UUID, str]:
        async with self._sessions() as session:
            return await document_repo.filenames(session, document_ids)


@dataclass(frozen=True, slots=True)
class OrchestratorSettings:
    evidence_threshold: float
    not_found_message: str
    blocked_message: str
    numeric_mismatch_message: str = "Yanıttaki sayılar kaynaklarla doğrulanamadı."


# The repair turn is written in the question's language and repeats the system rule on the
# answer language. In the first preview an English-only instruction made the repaired answer to a
# Turkish question come back in English: the model followed the last message, not the rule.
# Deliberately no hint that sources may spell numbers as words: that is measured on held-out
# questions in Phase 6 (ADR-0005, item 10).
NUMERIC_REPAIR_INSTRUCTIONS = {
    "tr": (
        "Cevabın, atıf yaptığın kaynaklarda geçmeyen sayılar içeriyor: {numbers}. Cevaptaki her "
        "sayı, atıf yapılan bir kaynakta rakamla ya da yazıyla geçmelidir. Yeni sayı hesaplama; "
        "rakamları kaynakların verdiği biçimde aktar. Kaynaklar bu sayıyı içermiyorsa "
        'answerable alanını false yap. "answer" alanını sorunun dilinde, yani Türkçe yaz; '
        "alıntılar kaynağın kendi dilinde, birebir kalsın. JSON nesnesinin tamamını yeniden döndür."
    ),
    "en": (
        "Your answer contains numbers that do not appear in the sources you cited: {numbers}. "
        "Every number in the answer must appear in a cited source, as digits or as words. Do not "
        "compute new numbers; state the figures exactly as the sources give them. If the sources "
        'do not contain the number, set answerable to false. Write "answer" in the language of '
        "the question, English; quotes stay verbatim in their source's language. Return the "
        "complete JSON object again."
    ),
}


def numeric_repair_messages(
    messages: Sequence[ChatMessage], answer: LLMAnswer, numbers: Sequence[str], question: str
) -> list[ChatMessage]:
    """The original conversation, the model's answer, and one correction naming the numbers,
    in the question's language."""
    instruction = NUMERIC_REPAIR_INSTRUCTIONS["tr" if looks_turkish(question) else "en"]
    return [
        *messages,
        ChatMessage(role="assistant", content=answer.model_dump_json()),
        ChatMessage(role="user", content=instruction.format(numbers=", ".join(numbers))),
    ]


class RAGOrchestrator:
    def __init__(
        self,
        *,
        input_guard: InputGuard,
        retriever: Retriever,
        catalog: DocumentCatalog,
        prompt_builder: PromptBuilder,
        llm: LLMProvider,
        output_guard: OutputGuard,
        settings: OrchestratorSettings,
        cache: AnswerCache | None = None,
        sink: QueryLogSink | None = None,
    ) -> None:
        self._input_guard = input_guard
        self._retriever = retriever
        self._catalog = catalog
        self._prompts = prompt_builder
        self._llm = llm
        self._output_guard = output_guard
        self._settings = settings
        self._cache: AnswerCache = cache or NullAnswerCache()
        self._sink: QueryLogSink = sink or StructlogQuerySink()

    async def answer(
        self,
        question: str,
        collection_id: uuid.UUID,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        *,
        bypass_cache: bool = False,
    ) -> QueryOutcome:
        watch = Stopwatch()
        async with watch.stage("total"):
            outcome = await self._run(question, collection_id, mode, watch, bypass_cache)
        outcome = replace(outcome, timings_ms={**outcome.timings_ms, **watch.timings_ms})
        await self._sink.record(outcome)
        return outcome

    async def _run(
        self,
        question: str,
        collection_id: uuid.UUID,
        mode: RetrievalMode,
        watch: Stopwatch,
        bypass_cache: bool,
    ) -> QueryOutcome:
        base = QueryOutcome(
            question=question,
            collection_id=collection_id,
            mode=mode,
            answer=self._settings.not_found_message,
            answerable=False,
            verdict=GuardrailVerdict.NO_EVIDENCE,
            guard_decision=GuardDecision.PASS,
        )

        async with watch.stage("input_guard"):
            guard = await self._input_guard.check(question)
        base = replace(
            base,
            guard_decision=guard.decision,
            injection_score=guard.score,
            injection_rules=guard.matched_rules,
        )
        if not guard.passed:
            return replace(
                base, answer=self._settings.blocked_message, verdict=GuardrailVerdict.BLOCKED_INPUT
            )

        if not await self._catalog.collection_exists(collection_id):
            msg = f"collection {collection_id} not found"
            raise NotFoundError(msg)

        # Phase 5: L1/L2 cache lookup goes here (ADR-0006); the hook is a no-op for now.
        if not bypass_cache:
            cached = await self._cache.get(collection_id, question)
            if cached is not None:
                return cached

        retrieval = await self._retriever.retrieve(question, collection_id, mode)
        timings = {
            ("retrieval" if name == "total" else name): ms
            for name, ms in retrieval.timings_ms.items()
        }
        hits = [r.hit for r in retrieval.results]
        async with watch.stage("gate"):
            gate = evaluate_evidence(retrieval.results, mode, self._settings.evidence_threshold)
        base = replace(
            base,
            top_rerank_score=gate.top_score,
            retrieved_chunk_ids=tuple(h.chunk_id for h in hits),
            timings_ms=timings,
        )
        if not gate.passed:
            return replace(base, guard_decision=GuardDecision.OUT_OF_SCOPE)

        async with watch.stage("prompt"):
            names = await self._catalog.document_names({h.document_id for h in hits})
            prompt = self._prompts.build(question, hits, names)
        async with watch.stage("llm"):
            try:
                result = await self._llm.generate_structured(prompt.messages, LLMAnswer)
            except LLMSchemaError:
                return replace(base, verdict=GuardrailVerdict.SCHEMA_INVALID, llm_called=True)
        base = replace(
            base,
            llm_called=True,
            llm_model=result.model,
            usage=result.usage,
            raw_answer=result.value.answer,
        )

        async with watch.stage("output_guard"):
            checked = self._output_guard.check(result.value, prompt, question)

        if checked.verdict is GuardrailVerdict.NUMERIC_MISMATCH:
            # One repair turn (ADR-0005): the model is told which numbers are not in its cited
            # sources. A second mismatch is refused; any other verdict is handled as usual.
            logger.info("numeric_repair", unsupported_numbers=list(checked.unsupported_numbers))
            repair = numeric_repair_messages(
                prompt.messages, result.value, checked.unsupported_numbers, question
            )
            base = replace(base, numeric_repair_attempted=True)
            async with watch.stage("llm_repair"):
                try:
                    repaired = await self._llm.generate_structured(repair, LLMAnswer)
                except LLMSchemaError:
                    return replace(base, verdict=GuardrailVerdict.SCHEMA_INVALID)
            usage = TokenUsage(
                prompt_tokens=result.usage.prompt_tokens + repaired.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens + repaired.usage.completion_tokens,
            )
            result = replace(repaired, usage=usage)
            base = replace(base, usage=usage, raw_answer=result.value.answer)
            async with watch.stage("output_guard_repair"):
                checked = self._output_guard.check(result.value, prompt, question)

        base = replace(
            base,
            verdict=checked.verdict,
            dropped=checked.dropped,
            unsupported_numbers=checked.unsupported_numbers,
        )
        if checked.verdict is GuardrailVerdict.NUMERIC_MISMATCH:
            return replace(base, answer=self._settings.numeric_mismatch_message)
        if checked.verdict is not GuardrailVerdict.PASSED:
            return base

        outcome = replace(
            base,
            answer=result.value.answer,
            answerable=True,
            citations=enrich(checked.citations),
        )
        # Phase 5: only verified answers are written to the cache (ADR-0006).
        if not bypass_cache:
            await self._cache.put(outcome)
        return outcome


def enrich(citations: Sequence[VerifiedCitation]) -> tuple[EnrichedCitation, ...]:
    """Citation fields come from the retrieved chunk and the database, never from the LLM."""
    return tuple(
        EnrichedCitation(
            source_id=c.source.source_id,
            chunk_id=c.source.hit.chunk_id,
            document_id=c.source.hit.document_id,
            document_name=c.source.document_name,
            page_start=c.source.hit.page_start,
            page_end=c.source.hit.page_end,
            section_path=c.source.hit.section_path,
            quote=c.quote,
            score=c.score,
        )
        for c in citations
    )
