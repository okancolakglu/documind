"""The query path (architecture.md §5): input guard → corpus generation → L1 exact cache →
embed once → L2 semantic cache → retrieve (same embedding) → evidence gate → generate → output
guard → enrich → cache write.

Every stage is timed. Each exit is a ``QueryOutcome`` with a ``GuardrailVerdict``; refusals use
the configured not-found or blocked message and never carry citations. The LLM is called at most
once per query (plus the provider's own schema repair and the numeric repair turn): never when
the input guard blocks, never on a cache hit, and never when the evidence gate finds no usable
evidence.

The cache (ADR-0006): ``corpus_version`` is read from Postgres on every query (a primary-key
lookup that doubles as the collection-exists check), never from Redis. Only answers that passed
every guardrail (verified citations, consistent numbers) and are answerable are written.
``bypass_cache`` skips reading and writing (``BYPASS``); a Redis failure is a ``MISS``.

``QueryLogSink`` receives every outcome. The API's sink enqueues a ``query_logs`` row for a
background writer, so logging never delays or fails a response (ADR-0008).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from typing import Any, Protocol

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
from documind.domain.language import QueryLanguage, detect_language
from documind.domain.ports import EmbeddingProvider, LLMProvider
from documind.domain.text import looks_turkish
from documind.observability.stopwatch import Stopwatch
from documind.repositories import collection_repo, document_repo
from documind.schemas.query import LLMAnswer
from documind.services.cache.scope import CacheHit, CacheScope, SemanticLookup
from documind.services.generation.prompt_builder import PromptBuilder
from documind.services.guardrails.citation_verifier import DroppedCitation, VerifiedCitation
from documind.services.guardrails.evidence_gate import evaluate_evidence
from documind.services.guardrails.input_guard import InputGuard
from documind.services.guardrails.output_guard import OutputGuard
from documind.services.retrieval.hybrid import RetrievalResult

logger = get_logger(__name__)


class Retriever(Protocol):
    async def retrieve(
        self,
        query: str,
        collection_id: uuid.UUID,
        mode: RetrievalMode,
        *,
        query_embedding: Sequence[float] | None = None,
    ) -> RetrievalResult: ...


class DocumentCatalog(Protocol):
    async def corpus_version(self, collection_id: uuid.UUID) -> int | None:
        """The collection's cache generation, or ``None`` if it does not exist."""
        ...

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
    language: QueryLanguage = "und"
    answer_fingerprint: str | None = None
    corpus_version: int | None = None
    cache_similarity: float | None = None  # SEMANTIC_HIT only
    # L2 lookup details (CACHE_SEMANTIC_MODE shadow or on); None when no lookup ran.
    semantic_mode: str | None = None
    semantic_lookup: SemanticLookup | None = None
    est_cost_usd: Decimal | None = Decimal(0)  # None = unknown price (observability/cost.py)
    timings_ms: dict[str, float] = field(default_factory=dict)


class AnswerCache(Protocol):
    """L1 exact + L2 semantic (ADR-0006). Implementations never raise on a Redis failure."""

    async def get_exact(self, scope: CacheScope, question: str) -> CacheHit | None: ...

    async def get_semantic(
        self, scope: CacheScope, question: str, embedding: Sequence[float]
    ) -> SemanticLookup | None: ...

    async def put(
        self,
        scope: CacheScope,
        question: str,
        embedding: Sequence[float],
        payload: str,
        *,
        write_semantic: bool = True,
    ) -> None: ...


class QueryLogSink(Protocol):
    """One ``query_logs`` row per request (ADR-0008). Must not block or raise."""

    async def record(self, outcome: QueryOutcome) -> None: ...


type CostFunction = Callable[[str | None, TokenUsage | None], Decimal | None]


class NullAnswerCache:
    async def get_exact(self, scope: CacheScope, question: str) -> CacheHit | None:
        return None

    async def get_semantic(
        self, scope: CacheScope, question: str, embedding: Sequence[float]
    ) -> SemanticLookup | None:
        return None

    async def put(
        self,
        scope: CacheScope,
        question: str,
        embedding: Sequence[float],
        payload: str,
        *,
        write_semantic: bool = True,
    ) -> None:
        return None


def _free(model: str | None, usage: TokenUsage | None) -> Decimal | None:
    return Decimal(0)


class StructlogQuerySink:
    async def record(self, outcome: QueryOutcome) -> None:
        logger.info(
            "query_answered",
            collection_id=str(outcome.collection_id),
            mode=outcome.mode.value,
            verdict=outcome.verdict.value,
            guard_decision=outcome.guard_decision.value,
            cache_status=outcome.cache_status.value,
            cache_similarity=outcome.cache_similarity,
            semantic_mode=outcome.semantic_mode,
            semantic_would_hit=(
                outcome.semantic_lookup.hit is not None if outcome.semantic_lookup else None
            ),
            semantic_nearest=(
                outcome.semantic_lookup.nearest_similarity if outcome.semantic_lookup else None
            ),
            language=outcome.language,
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

    async def corpus_version(self, collection_id: uuid.UUID) -> int | None:
        async with self._sessions() as session:
            return await collection_repo.corpus_version(session, collection_id)

    async def document_names(self, document_ids: set[uuid.UUID]) -> dict[uuid.UUID, str]:
        async with self._sessions() as session:
            return await document_repo.filenames(session, document_ids)


@dataclass(frozen=True, slots=True)
class OrchestratorSettings:
    evidence_threshold: float
    not_found_message: str
    blocked_message: str
    numeric_mismatch_message: str = "Yanıttaki sayılar kaynaklarla doğrulanamadı."
    cache_semantic_mode: str = "shadow"  # off | shadow | on (CACHE_SEMANTIC_MODE)
    numeric_repair_hint: bool = False  # NUMERIC_REPAIR_NUMBER_WORDS_HINT (experiment)


# The repair turn is written in the question's language and repeats the system rule on the
# answer language. In the first preview an English-only instruction made the repaired answer to a
# Turkish question come back in English: the model followed the last message, not the rule.
# The number-words hint is off by default: it is measured on held-out questions in Phase 6
# before it may become the default (ADR-0005, item 10).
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


NUMBER_WORDS_HINTS = {
    "tr": (
        " Kaynaklar sayıları rakam yerine bitişik yazıyla da yazabilir (örneğin "
        '"ikiyüzyetmiş" = 270, "yedibuçuk" = 7,5); kaynaktaki sayıyı bu biçimde de ara.'
    ),
    "en": (
        " Sources may spell a number as words instead of digits (for example "
        '"two hundred and seventy" = 270); look for the number in that form too.'
    ),
}


def numeric_repair_messages(
    messages: Sequence[ChatMessage],
    answer: LLMAnswer,
    numbers: Sequence[str],
    question: str,
    *,
    number_words_hint: bool = False,
) -> list[ChatMessage]:
    """The original conversation, the model's answer, and one correction naming the numbers,
    in the question's language."""
    language = "tr" if looks_turkish(question) else "en"
    instruction = NUMERIC_REPAIR_INSTRUCTIONS[language].format(numbers=", ".join(numbers))
    if number_words_hint:
        instruction += NUMBER_WORDS_HINTS[language]
    return [
        *messages,
        ChatMessage(role="assistant", content=answer.model_dump_json()),
        ChatMessage(role="user", content=instruction),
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
        embeddings: EmbeddingProvider,
        answer_fingerprint: str,
        cache: AnswerCache | None = None,
        sink: QueryLogSink | None = None,
        cost: CostFunction | None = None,
    ) -> None:
        self._input_guard = input_guard
        self._retriever = retriever
        self._catalog = catalog
        self._prompts = prompt_builder
        self._llm = llm
        self._output_guard = output_guard
        self._settings = settings
        self._embeddings = embeddings
        self._fingerprint = answer_fingerprint
        self._cache: AnswerCache = cache or NullAnswerCache()
        self._sink: QueryLogSink = sink or StructlogQuerySink()
        self._cost: CostFunction = cost or _free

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
            language=detect_language(question),
            answer_fingerprint=self._fingerprint,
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

        async with watch.stage("corpus_version"):
            corpus_version = await self._catalog.corpus_version(collection_id)
        if corpus_version is None:
            msg = f"collection {collection_id} not found"
            raise NotFoundError(msg)
        scope = CacheScope(
            collection_id=collection_id,
            corpus_version=corpus_version,
            fingerprint=self._fingerprint,
            mode=mode,
            language=base.language,
        )
        base = replace(
            base,
            corpus_version=corpus_version,
            cache_status=CacheStatus.BYPASS if bypass_cache else CacheStatus.MISS,
        )

        if not bypass_cache:
            async with watch.stage("cache_exact"):
                hit = await self._cache.get_exact(scope, question)
            if hit is not None:
                return served_from_cache(base, hit, CacheStatus.EXACT_HIT)

        # Embedded once: the L2 lookup and the vector search use the same vector.
        async with watch.stage("embed"):
            embedding = await self._embeddings.embed_query(question)

        # CACHE_SEMANTIC_MODE: off = no L2; shadow = look up and log, never serve; on = serve.
        semantic_mode = self._settings.cache_semantic_mode
        if not bypass_cache and semantic_mode != "off":
            async with watch.stage("cache_semantic"):
                lookup = await self._cache.get_semantic(scope, question, embedding)
            base = replace(base, semantic_mode=semantic_mode, semantic_lookup=lookup)
            if semantic_mode == "on" and lookup is not None and lookup.hit is not None:
                return served_from_cache(base, lookup.hit, CacheStatus.SEMANTIC_HIT)

        retrieval = await self._retriever.retrieve(
            question, collection_id, mode, query_embedding=embedding
        )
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
            est_cost_usd=self._cost(result.model, result.usage),
            raw_answer=result.value.answer,
        )

        async with watch.stage("output_guard"):
            checked = self._output_guard.check(result.value, prompt, question)

        if checked.verdict is GuardrailVerdict.NUMERIC_MISMATCH:
            # One repair turn (ADR-0005): the model is told which numbers are not in its cited
            # sources. A second mismatch is refused; any other verdict is handled as usual.
            logger.info("numeric_repair", unsupported_numbers=list(checked.unsupported_numbers))
            repair = numeric_repair_messages(
                prompt.messages,
                result.value,
                checked.unsupported_numbers,
                question,
                number_words_hint=self._settings.numeric_repair_hint,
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
            base = replace(
                base,
                usage=usage,
                est_cost_usd=self._cost(result.model, usage),
                raw_answer=result.value.answer,
            )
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
        # Only here: every guardrail passed, citations are verified, numbers are consistent.
        if not bypass_cache and outcome.citations:
            async with watch.stage("cache_write"):
                await self._cache.put(
                    scope,
                    question,
                    embedding,
                    encode_answer(outcome),
                    write_semantic=self._settings.cache_semantic_mode != "off",
                )
        return outcome


CACHE_PAYLOAD_VERSION = 1


def encode_answer(outcome: QueryOutcome) -> str:
    """The cached part of a verified answer. Citations were enriched from the database at
    write time; the corpus generation in the key guarantees they are still current."""
    return json.dumps(
        {
            "v": CACHE_PAYLOAD_VERSION,
            "question": outcome.question,
            "answer": outcome.answer,
            "citations": [
                {
                    **asdict(c),
                    "chunk_id": str(c.chunk_id),
                    "document_id": str(c.document_id),
                }
                for c in outcome.citations
            ],
            "top_rerank_score": outcome.top_rerank_score,
            "retrieved_chunk_ids": [str(c) for c in outcome.retrieved_chunk_ids],
            "llm_model": outcome.llm_model,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def decode_citations(items: Sequence[dict[str, Any]]) -> tuple[EnrichedCitation, ...]:
    return tuple(
        EnrichedCitation(
            **{
                **item,
                "chunk_id": uuid.UUID(item["chunk_id"]),
                "document_id": uuid.UUID(item["document_id"]),
            }
        )
        for item in items
    )


def served_from_cache(base: QueryOutcome, hit: CacheHit, status: CacheStatus) -> QueryOutcome:
    """A cached verified answer: no LLM call, no tokens, no cost. Usage and timings describe
    this request, not the one that produced the answer."""
    data = json.loads(hit.payload)
    return replace(
        base,
        answer=data["answer"],
        answerable=True,
        verdict=GuardrailVerdict.PASSED,
        cache_status=status,
        cache_similarity=hit.similarity,
        citations=decode_citations(data["citations"]),
        top_rerank_score=data["top_rerank_score"],
        retrieved_chunk_ids=tuple(uuid.UUID(c) for c in data["retrieved_chunk_ids"]),
        est_cost_usd=Decimal(0),
    )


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
