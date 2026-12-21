"""Assembly of the query path from settings; shared by the API and the evaluation tools."""

from __future__ import annotations

from documind.core.config import Settings
from documind.domain.ports import EmbeddingProvider, InjectionClassifier, LLMProvider
from documind.services.cache.scope import answer_fingerprint
from documind.services.generation.prompt_builder import PromptBuilder
from documind.services.guardrails.citation_verifier import CitationVerifier
from documind.services.guardrails.input_guard import InputGuard
from documind.services.guardrails.output_guard import OutputGuard
from documind.services.rag_orchestrator import (
    AnswerCache,
    CostFunction,
    DocumentCatalog,
    OrchestratorSettings,
    QueryLogSink,
    RAGOrchestrator,
    Retriever,
)


def build_input_guard(
    settings: Settings, classifier: InjectionClassifier | None = None
) -> InputGuard:
    return InputGuard(
        max_chars=settings.max_query_chars,
        threshold=settings.injection_threshold,
        classifier=classifier,
        classifier_threshold=settings.injection_classifier_threshold,
    )


def build_output_guard(settings: Settings) -> OutputGuard:
    return OutputGuard(
        CitationVerifier(
            min_ratio=settings.citation_min_ratio,
            min_quote_chars=settings.citation_min_quote_chars,
        )
    )


def build_orchestrator(
    settings: Settings,
    *,
    retriever: Retriever,
    llm: LLMProvider,
    embeddings: EmbeddingProvider,
    catalog: DocumentCatalog,
    classifier: InjectionClassifier | None = None,
    cache: AnswerCache | None = None,
    sink: QueryLogSink | None = None,
    cost: CostFunction | None = None,
) -> RAGOrchestrator:
    return RAGOrchestrator(
        input_guard=build_input_guard(settings, classifier),
        retriever=retriever,
        catalog=catalog,
        prompt_builder=PromptBuilder(settings.prompt_version),
        llm=llm,
        output_guard=build_output_guard(settings),
        settings=OrchestratorSettings(
            evidence_threshold=settings.evidence_threshold,
            not_found_message=settings.not_found_message,
            blocked_message=settings.blocked_message,
            numeric_mismatch_message=settings.numeric_mismatch_message,
            cache_semantic_mode=settings.cache_semantic_mode,
            numeric_repair_hint=settings.numeric_repair_number_words_hint,
        ),
        embeddings=embeddings,
        answer_fingerprint=answer_fingerprint(settings),
        cache=cache,
        sink=sink,
        cost=cost,
    )
