from __future__ import annotations

import pytest

from documind.domain.ports import EmbeddingProvider, FileStorage, LLMProvider, Reranker
from documind.providers.embeddings.http import OllamaEmbeddingProvider, OpenAIEmbeddingProvider
from documind.providers.factory import (
    build_embedding_provider,
    build_llm_provider,
    build_providers,
    build_reranker,
    build_token_counter,
)
from tests.conftest import make_settings


def test_default_settings_build_fakes(tmp_path: object) -> None:
    providers = build_providers(make_settings(embedding_dim=256))
    assert isinstance(providers.llm, LLMProvider)
    assert isinstance(providers.embeddings, EmbeddingProvider)
    assert providers.embeddings.dim == 256
    assert isinstance(providers.reranker, Reranker)
    assert isinstance(providers.storage, FileStorage)


@pytest.mark.parametrize(
    ("builder", "overrides", "phase"),
    [
        (build_llm_provider, {"llm_provider": "ollama"}, "Phase 4"),
        (build_llm_provider, {"llm_provider": "openai", "openai_api_key": "k"}, "Phase 4"),
        (build_llm_provider, {"llm_provider": "anthropic", "anthropic_api_key": "k"}, "Phase 4"),
        (build_llm_provider, {"llm_provider": "gemini", "gemini_api_key": "k"}, "Phase 4"),
        (build_reranker, {"reranker_provider": "cross_encoder"}, "Phase 3"),
    ],
)
def test_unimplemented_providers_name_their_phase(
    builder: object, overrides: dict[str, object], phase: str
) -> None:
    assert callable(builder)
    with pytest.raises(NotImplementedError, match=phase):
        builder(make_settings(**overrides))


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
