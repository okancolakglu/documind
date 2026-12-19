from __future__ import annotations

import pytest

from documind.domain.entities import LLMResult, TokenUsage


def test_token_usage_total() -> None:
    assert TokenUsage(prompt_tokens=10, completion_tokens=5).total_tokens == 15


def test_token_usage_rejects_negative_counts() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        TokenUsage(prompt_tokens=-1, completion_tokens=0)


def test_llm_result_is_immutable() -> None:
    result = LLMResult(value="x", model="m", usage=TokenUsage(1, 1), latency_ms=1.0)
    with pytest.raises(AttributeError):
        result.model = "other"  # type: ignore[misc]
