from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from documind.core.config import LLMProviderName, Settings
from tests.conftest import make_settings


def test_defaults_match_the_architecture() -> None:
    s = make_settings()
    assert (s.vector_top_k, s.lexical_top_k, s.rrf_k, s.fusion_top_k, s.rerank_top_k) == (
        50,
        50,
        60,
        20,
        5,
    )
    assert s.evidence_threshold == 0.40
    assert s.evidence_threshold_calibrated_for == s.reranker_identity
    assert s.citation_min_ratio == 90
    assert s.cache_similarity_threshold == 0.95
    assert s.cache_semantic_mode == "shadow"
    assert s.cache_ttl_seconds == 86_400
    assert s.embedding_dim == 1024
    assert (s.chunk_target_tokens, s.chunk_overlap_ratio) == (450, 0.15)
    assert (s.eval_gate_hit5_fail_drop, s.eval_gate_mrr_max_drop) == (0.04, 0.025)
    assert s.llm_provider is LLMProviderName.FAKE


def test_embedding_dim_above_hnsw_limit_is_rejected() -> None:
    with pytest.raises(ValidationError, match="2000"):
        make_settings(embedding_dim=2001)


def test_embedding_dim_at_hnsw_limit_is_accepted() -> None:
    assert make_settings(embedding_dim=2000).embedding_dim == 2000


def test_rerank_top_k_cannot_exceed_fusion_top_k() -> None:
    with pytest.raises(ValidationError, match="rerank_top_k"):
        make_settings(fusion_top_k=5, rerank_top_k=6)


@pytest.mark.parametrize(
    ("provider", "key_field"),
    [
        ("openai", "openai_api_key"),
        ("anthropic", "anthropic_api_key"),
        ("gemini", "gemini_api_key"),
    ],
)
def test_paid_provider_without_key_is_rejected(provider: str, key_field: str) -> None:
    with pytest.raises(ValidationError, match=f"{provider.upper()}_API_KEY"):
        make_settings(llm_provider=provider)
    with pytest.raises(ValidationError, match="API_KEY"):
        make_settings(llm_provider=provider, **{key_field: "   "})
    assert make_settings(llm_provider=provider, **{key_field: "sk-test"}).llm_provider == provider


def test_free_providers_need_no_key() -> None:
    assert make_settings(llm_provider="ollama").llm_provider is LLMProviderName.OLLAMA


def test_api_keys_are_secret() -> None:
    s = make_settings(llm_provider="openai", openai_api_key="sk-very-secret")
    assert isinstance(s.openai_api_key, SecretStr)
    assert "sk-very-secret" not in repr(s)
    assert "sk-very-secret" not in str(s.model_dump())


def test_values_come_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("RRF_K", "42")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_provider is LLMProviderName.ANTHROPIC
    assert s.rrf_k == 42


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_settings(llm_provider="litellm")


def test_settings_are_immutable() -> None:
    s = make_settings()
    with pytest.raises(ValidationError):
        s.rrf_k = 1  # type: ignore[misc]


def test_ef_search_must_cover_vector_top_k() -> None:
    with pytest.raises(ValueError, match="hnsw_ef_search"):
        make_settings(hnsw_ef_search=20, vector_top_k=50)
