"""The number-words hint of the numeric repair turn (ADR-0005 experiment, off by default)."""

from __future__ import annotations

from documind.domain.entities import ChatMessage
from documind.schemas.query import LLMAnswer
from documind.services.rag_orchestrator import NUMBER_WORDS_HINTS, numeric_repair_messages

ANSWER = LLMAnswer(answerable=True, answer="260 saat", citations=[])
PROMPT = [ChatMessage(role="system", content="s"), ChatMessage(role="user", content="u")]


def test_the_hint_is_off_by_default_and_in_the_question_language() -> None:
    plain = numeric_repair_messages(PROMPT, ANSWER, ["260"], "Fazla çalışma kaç saat?")
    hinted = numeric_repair_messages(
        PROMPT, ANSWER, ["260"], "Fazla çalışma kaç saat?", number_words_hint=True
    )
    assert "ikiyüzyetmiş" not in plain[-1].content
    assert hinted[-1].content == plain[-1].content + NUMBER_WORDS_HINTS["tr"]
    english = numeric_repair_messages(
        PROMPT, ANSWER, ["260"], "How many hours of overtime?", number_words_hint=True
    )
    assert english[-1].content.endswith(NUMBER_WORDS_HINTS["en"])
    assert "260" in hinted[-1].content
