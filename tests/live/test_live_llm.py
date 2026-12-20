"""Smoke tests against a real LLM. Never in CI (CLAUDE.md rule 3).

Run explicitly, for example against a local Ollama:

    DOCUMIND_LIVE=1 LLM_PROVIDER=ollama uv run pytest -m live -s

A paid provider needs its key in the environment and the user's approval first.
"""

from __future__ import annotations

import os

import pytest

from documind.core.config import Settings
from documind.providers.factory import build_llm_provider
from documind.schemas.query import LLMAnswer
from documind.services.generation.prompt_builder import PromptBuilder
from documind.services.guardrails.citation_verifier import CitationVerifier
from tests.unit.query_support import EN_HIT, NAMES, TR_HIT

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("DOCUMIND_LIVE") != "1", reason="set DOCUMIND_LIVE=1 to call a real LLM"
    ),
]


# Captured at import time: the autouse fixture in tests/conftest.py strips settings variables
# from the environment before each test, and a live run needs them.
_ENVIRONMENT = dict(os.environ)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    fields = {name.upper() for name in Settings.model_fields}
    for key, value in _ENVIRONMENT.items():
        if key.upper() in fields:
            monkeypatch.setenv(key, value)
    return Settings()


async def test_real_llm_returns_schema_valid_grounded_answer(settings: Settings) -> None:
    llm = build_llm_provider(settings)
    prompt = PromptBuilder(settings.prompt_version).build(
        "Doğum izni toplam kaç haftadır?", [TR_HIT, EN_HIT], NAMES
    )
    result = await llm.generate_structured(prompt.messages, LLMAnswer)
    assert result.value.answerable
    verified = CitationVerifier(min_ratio=90, min_quote_chars=12).verify(
        result.value.citations, prompt.sources
    )
    assert verified.valid, result.value
    assert result.usage.completion_tokens > 0
