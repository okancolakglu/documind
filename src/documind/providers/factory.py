"""The single place where concrete adapters are chosen (ADR-0007, import-linter contract 5).

Everything else depends on the Protocols in ``documind.domain.ports``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NoReturn

from documind.core.config import (
    EmbeddingProviderName,
    LLMProviderName,
    RerankerProviderName,
    Settings,
    StorageBackend,
)
from documind.domain.ports import EmbeddingProvider, FileStorage, LLMProvider, Reranker
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.llm.fake import FakeLLMProvider
from documind.providers.reranker.fake import FakeReranker
from documind.providers.storage.local import LocalFileStorage


@dataclass(frozen=True, slots=True)
class Providers:
    llm: LLMProvider
    embeddings: EmbeddingProvider
    reranker: Reranker
    storage: FileStorage


def build_llm_provider(settings: Settings) -> LLMProvider:
    match settings.llm_provider:
        case LLMProviderName.FAKE:
            return FakeLLMProvider(model_name=settings.llm_model)
        case (
            LLMProviderName.OLLAMA
            | LLMProviderName.OPENAI
            | LLMProviderName.ANTHROPIC
            | LLMProviderName.GEMINI
        ):
            _not_yet(f"LLM provider {settings.llm_provider.value!r}", "Phase 4 (Generation)")


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    match settings.embedding_provider:
        case EmbeddingProviderName.FAKE:
            return FakeEmbeddingProvider(dim=settings.embedding_dim)
        case EmbeddingProviderName.SENTENCE_TRANSFORMERS:
            _not_yet("embedding provider 'sentence_transformers'", "Phase 2 (Ingestion)")


def build_reranker(settings: Settings) -> Reranker:
    match settings.reranker_provider:
        case RerankerProviderName.FAKE:
            return FakeReranker()
        case RerankerProviderName.CROSS_ENCODER:
            _not_yet("reranker 'cross_encoder'", "Phase 3 (Retrieval)")


def build_file_storage(settings: Settings) -> FileStorage:
    match settings.storage_backend:
        case StorageBackend.LOCAL:
            return LocalFileStorage(settings.storage_root)


def build_providers(settings: Settings) -> Providers:
    return Providers(
        llm=build_llm_provider(settings),
        embeddings=build_embedding_provider(settings),
        reranker=build_reranker(settings),
        storage=build_file_storage(settings),
    )


def _not_yet(what: str, phase: str) -> NoReturn:
    msg = f"{what} is not implemented yet; it is added in {phase}. Use 'fake' until then."
    raise NotImplementedError(msg)
