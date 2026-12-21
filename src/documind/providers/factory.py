"""The single place where concrete adapters are chosen (ADR-0007, import-linter contract 5).

Everything else depends on the Protocols in ``documind.domain.ports``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from documind.core.config import (
    EmbeddingProviderName,
    LLMProviderName,
    RerankerProviderName,
    Settings,
    StorageBackend,
)
from documind.domain.entities import ChatMessage
from documind.domain.ports import (
    EmbeddingProvider,
    FileStorage,
    InjectionClassifier,
    LLMProvider,
    Reranker,
    SchemaModel,
    TokenCounter,
)
from documind.providers.devices import resolve_device
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.embeddings.http import OllamaEmbeddingProvider, OpenAIEmbeddingProvider
from documind.providers.llm.anthropic import AnthropicLLMProvider
from documind.providers.llm.fake import FakeLLMProvider
from documind.providers.llm.gemini import GeminiLLMProvider
from documind.providers.llm.ollama import OllamaLLMProvider
from documind.providers.llm.openai import OpenAILLMProvider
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
    injection_classifier: InjectionClassifier | None = None

    async def aclose(self) -> None:
        """Close adapters that hold network clients."""
        for adapter in (self.llm, self.embeddings, self.reranker):
            close = getattr(adapter, "aclose", None)
            if close is not None:
                await close()


def build_llm_provider(settings: Settings) -> LLMProvider:
    model = settings.resolved_llm_model
    match settings.llm_provider:
        case LLMProviderName.FAKE:
            # Outside tests (compose with the fake defaults) every question gets a refusal, so
            # /v1/query works end to end without a model. Tests script their own outputs.
            return FakeLLMProvider(responder=_fake_refusal, model_name=model)
        case LLMProviderName.OLLAMA:
            return OllamaLLMProvider(
                model,
                base_url=settings.ollama_base_url,
                temperature=settings.llm_temperature,
                num_ctx=settings.ollama_num_ctx,
                think=settings.ollama_think,
                seed=settings.ollama_seed,
                keep_alive=settings.ollama_keep_alive,
                timeout_seconds=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
                max_output_tokens=settings.llm_max_output_tokens,
            )
        case LLMProviderName.OPENAI:
            return OpenAILLMProvider(
                model,
                api_key=_secret(settings, LLMProviderName.OPENAI),
                base_url=settings.openai_base_url,
                timeout_seconds=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
                max_output_tokens=settings.llm_max_output_tokens,
            )
        case LLMProviderName.ANTHROPIC:
            return AnthropicLLMProvider(
                model,
                api_key=_secret(settings, LLMProviderName.ANTHROPIC),
                base_url=settings.anthropic_base_url,
                effort=settings.anthropic_effort,
                timeout_seconds=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
                max_output_tokens=settings.llm_max_output_tokens,
            )
        case LLMProviderName.GEMINI:
            return GeminiLLMProvider(
                model,
                api_key=_secret(settings, LLMProviderName.GEMINI),
                base_url=settings.gemini_base_url,
                temperature=settings.llm_temperature,
                timeout_seconds=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
                max_output_tokens=settings.llm_max_output_tokens,
            )


def _fake_refusal(messages: Sequence[ChatMessage], schema: type[SchemaModel]) -> str:
    return '{"answerable": false, "answer": "fake LLM", "citations": []}'


def _secret(settings: Settings, provider: LLMProviderName) -> str:
    key = settings.api_key_for(provider)
    assert key is not None  # noqa: S101 - guaranteed by settings validation
    return key.get_secret_value()


def build_injection_classifier(settings: Settings) -> InjectionClassifier | None:
    """The optional classifier of the input guard (ADR-0005); loads a model when enabled."""
    if not settings.injection_classifier_enabled:
        return None
    from documind.providers.classifiers.prompt_injection import TransformersInjectionClassifier

    return TransformersInjectionClassifier(
        settings.injection_classifier_model,
        revision=settings.injection_classifier_revision,
        device=resolve_device(settings.resolved_reranker_device),
    )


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
                device=resolve_device(settings.resolved_embedding_device),
                max_seq_length=settings.embedding_max_seq_length,
                revision=settings.embedding_revision,
                cuda_fp16=settings.cuda_fp16,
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
                device=resolve_device(settings.resolved_reranker_device),
                concurrency=settings.rerank_concurrency,
                revision=settings.reranker_revision,
                trust_remote_code=settings.reranker_trust_remote_code,
                cuda_fp16=settings.cuda_fp16,
            )


def build_file_storage(settings: Settings) -> FileStorage:
    match settings.storage_backend:
        case StorageBackend.LOCAL:
            return LocalFileStorage(settings.storage_root)


def build_token_counter(settings: Settings) -> TokenCounter:
    if settings.tokenizer == "whitespace":
        return WhitespaceCounter()
    return tiktoken_counter(settings.tokenizer.removeprefix("tiktoken:"))


def build_judge_provider(settings: Settings) -> LLMProvider:
    """The evaluation judge (ADR-0016): the same adapters as the generator, with the judge's
    provider and model, temperature 0, a fixed seed and its own context, output and timeout
    limits. The settings copy is not re-validated: the judge-differs-from-generator rule was
    checked on ``settings``."""
    judge = settings.model_copy(
        update={
            "llm_provider": settings.judge_provider,
            "llm_model": settings.resolved_judge_model,
            "llm_temperature": 0.0,
            "llm_max_output_tokens": settings.judge_max_output_tokens,
            "llm_timeout_seconds": settings.judge_timeout_seconds,
            "ollama_num_ctx": settings.judge_num_ctx,
            "ollama_seed": settings.judge_seed,
            "ollama_keep_alive": settings.judge_keep_alive,
        }
    )
    return build_llm_provider(judge)


def build_providers(settings: Settings) -> Providers:
    return Providers(
        llm=build_llm_provider(settings),
        embeddings=build_embedding_provider(settings),
        reranker=build_reranker(settings),
        storage=build_file_storage(settings),
        tokenizer=build_token_counter(settings),
        injection_classifier=build_injection_classifier(settings),
    )
