from __future__ import annotations

import pytest

from documind.domain.ports import EmbeddingProvider, FileStorage, LLMProvider, Reranker
from documind.providers.factory import (
    build_embedding_provider,
    build_llm_provider,
    build_providers,
    build_reranker,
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
        (
            build_embedding_provider,
            {"embedding_provider": "sentence_transformers"},
            "Phase 2",
        ),
        (build_reranker, {"reranker_provider": "cross_encoder"}, "Phase 3"),
    ],
)
def test_unimplemented_providers_name_their_phase(
    builder: object, overrides: dict[str, object], phase: str
) -> None:
    assert callable(builder)
    with pytest.raises(NotImplementedError, match=phase):
        builder(make_settings(**overrides))
