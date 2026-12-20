from __future__ import annotations

import pytest

from documind.domain.ports import EmbeddingProvider, FileStorage, LLMProvider, Reranker
from documind.providers.embeddings.http import OllamaEmbeddingProvider, OpenAIEmbeddingProvider
from documind.providers.factory import (
    build_embedding_provider,
    build_llm_provider,
    build_providers,
    build_token_counter,
)
from documind.providers.llm.anthropic import AnthropicLLMProvider
from documind.providers.llm.fake import FakeLLMProvider
from documind.providers.llm.gemini import GeminiLLMProvider
from documind.providers.llm.ollama import OllamaLLMProvider
from documind.providers.llm.openai import OpenAILLMProvider
from tests.conftest import make_settings


def test_default_settings_build_fakes(tmp_path: object) -> None:
    providers = build_providers(make_settings(embedding_dim=256))
    assert isinstance(providers.llm, LLMProvider)
    assert isinstance(providers.embeddings, EmbeddingProvider)
    assert providers.embeddings.dim == 256
    assert isinstance(providers.reranker, Reranker)
    assert isinstance(providers.storage, FileStorage)


@pytest.mark.parametrize(
    ("overrides", "expected", "model"),
    [
        ({"llm_provider": "ollama"}, OllamaLLMProvider, "qwen3.5:4b"),
        ({"llm_provider": "openai", "openai_api_key": "k"}, OpenAILLMProvider, "gpt-5-mini"),
        (
            {"llm_provider": "anthropic", "anthropic_api_key": "k"},
            AnthropicLLMProvider,
            "claude-opus-5-5",
        ),
        (
            {"llm_provider": "gemini", "gemini_api_key": "k", "llm_model": "gemini-x"},
            GeminiLLMProvider,
            "gemini-x",
        ),
        ({}, FakeLLMProvider, "fake-llm"),
    ],
)
def test_llm_providers_are_selected_by_settings(
    overrides: dict[str, object], expected: type, model: str
) -> None:
    provider = build_llm_provider(make_settings(**overrides))
    assert isinstance(provider, expected)
    assert isinstance(provider, LLMProvider)
    assert provider.model_name == model


def test_injection_classifier_is_off_by_default() -> None:
    assert build_providers(make_settings()).injection_classifier is None


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"embedding_provider": "openai", "openai_api_key": "k"}, OpenAIEmbeddingProvider),
        ({"embedding_provider": "ollama"}, OllamaEmbeddingProvider),
    ],
)
def test_http_embedding_providers_are_selected_by_settings(
    overrides: dict[str, object], expected: type
) -> None:
    provider = build_embedding_provider(make_settings(**overrides))
    assert isinstance(provider, expected)
    assert provider.dim == 1024


def test_token_counter_is_selected_by_settings() -> None:
    counter = build_token_counter(make_settings(tokenizer="whitespace"))
    assert counter.name == "whitespace"
    assert counter.count("İş Kanunu madde 17") == 4
