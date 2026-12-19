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
from documind.domain.ports import (
    EmbeddingProvider,
    FileStorage,
    LLMProvider,
    Reranker,
    TokenCounter,
)
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.embeddings.http import OllamaEmbeddingProvider, OpenAIEmbeddingProvider
from documind.providers.llm.fake import FakeLLMProvider
from documind.providers.reranker.fake import FakeReranker
from documind.providers.storage.local import LocalFileStorage
from documind.providers.tokenizers.counters import WhitespaceCounter, tiktoken_counter


@dataclass(frozen=True, slots=True)
class Providers:
    llm: LLMProvider
    embeddings: EmbeddingProvider
    reranker: Reranker
    storage: FileStorage
    tokenizer: TokenCounter

    async def aclose(self) -> None:
        """Close adapters that hold network clients."""
        for adapter in (self.llm, self.embeddings, self.reranker):
            close = getattr(adapter, "aclose", None)
            if close is not None:
                await close()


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
    """Build the embedding adapter. For sentence-transformers this loads the model, so call it
    once per process (lifespan / worker startup) and off the event loop."""
    match settings.embedding_provider:
        case EmbeddingProviderName.FAKE:
            return FakeEmbeddingProvider(dim=settings.embedding_dim)
        case EmbeddingProviderName.SENTENCE_TRANSFORMERS:
            # Imported lazily: torch is an optional extra and slow to import.
            from documind.providers.embeddings.sentence_transformers import (
                SentenceTransformerEmbeddingProvider,
            )

            return SentenceTransformerEmbeddingProvider(
                settings.embedding_model,
                dim=settings.embedding_dim,
                batch_size=settings.embedding_batch_size,
                device=settings.embedding_device,
                max_seq_length=settings.embedding_max_seq_length,
                revision=settings.embedding_revision,
            )
        case EmbeddingProviderName.OPENAI:
            key = settings.openai_api_key
            assert key is not None  # noqa: S101 - guaranteed by settings validation
            return OpenAIEmbeddingProvider(
                settings.embedding_model,
                dim=settings.embedding_dim,
                api_key=key.get_secret_value(),
                base_url=settings.openai_base_url,
                batch_size=settings.embedding_batch_size,
                timeout_seconds=settings.http_timeout_seconds,
            )
        case EmbeddingProviderName.OLLAMA:
            return OllamaEmbeddingProvider(
                settings.embedding_model,
                dim=settings.embedding_dim,
                base_url=settings.ollama_base_url,
                batch_size=settings.embedding_batch_size,
                timeout_seconds=settings.http_timeout_seconds,
            )


def build_reranker(settings: Settings) -> Reranker:
    match settings.reranker_provider:
        case RerankerProviderName.FAKE:
            return FakeReranker()
        case RerankerProviderName.CROSS_ENCODER:
            from documind.providers.reranker.cross_encoder import CrossEncoderReranker

            return CrossEncoderReranker(
                settings.reranker_model,
                max_length=settings.reranker_max_length,
                batch_size=settings.reranker_batch_size,
                device=settings.reranker_device,
                concurrency=settings.rerank_concurrency,
                revision=settings.reranker_revision,
                trust_remote_code=settings.reranker_trust_remote_code,
            )


def build_file_storage(settings: Settings) -> FileStorage:
    match settings.storage_backend:
        case StorageBackend.LOCAL:
            return LocalFileStorage(settings.storage_root)


def build_token_counter(settings: Settings) -> TokenCounter:
    if settings.tokenizer == "whitespace":
        return WhitespaceCounter()
    return tiktoken_counter(settings.tokenizer.removeprefix("tiktoken:"))


def build_providers(settings: Settings) -> Providers:
    return Providers(
        llm=build_llm_provider(settings),
        embeddings=build_embedding_provider(settings),
        reranker=build_reranker(settings),
        storage=build_file_storage(settings),
        tokenizer=build_token_counter(settings),
    )


def _not_yet(what: str, phase: str) -> NoReturn:
    msg = f"{what} is not implemented yet; it is added in {phase}. Use 'fake' until then."
    raise NotImplementedError(msg)
