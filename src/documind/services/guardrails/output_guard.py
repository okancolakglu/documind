"""Output guard (ADR-0005): what may leave the system after the LLM answered.

Checks, in this order:

1. **System-prompt leak.** The canary token, or a whole rule sentence of the system prompt, in
   the answer or a quote -> ``OUTPUT_LEAK``. Prompt-extraction attempts that got past the input
   guard end here.
2. **``answerable``.** ``false`` -> ``NOT_ANSWERABLE``; any citations are ignored.
3. **Citations.** Verified with ``CitationVerifier``; invalid ones are dropped. Answerable but
   no valid citation left -> ``CITATION_FAILED``. An unsupported answer becomes a refusal.

Schema validity is checked before this guard: the provider validates the output against the
Pydantic schema (one repair turn, then ``SCHEMA_INVALID``).

**Numbers** in the answer that occur neither in the question nor in a cited source are reported
as ``unsupported_numbers`` but do not block. Legitimate answers compute numbers (qa_v1 q10:
8 + 16 = 24 weeks), so a hard rule would refuse correct answers. The flag feeds the
``parametric_leak`` analysis of the eval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from documind.domain.entities import GuardrailVerdict
from documind.schemas.query import LLMAnswer
from documind.services.generation.prompt_builder import CANARY, BuiltPrompt
from documind.services.guardrails.citation_verifier import (
    CitationVerifier,
    DroppedCitation,
    VerifiedCitation,
    comparable,
)

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_LEAK_MIN_WORDS = 8
_LEAK_MIN_RATIO = 90.0


@dataclass(frozen=True, slots=True)
class OutputGuardResult:
    verdict: GuardrailVerdict
    citations: tuple[VerifiedCitation, ...] = ()
    dropped: tuple[DroppedCitation, ...] = ()
    unsupported_numbers: tuple[str, ...] = ()


def numbers_in(text: str) -> set[str]:
    """Numbers as digit strings: "1.000", "1,000" and "1000" compare equal."""
    return {re.sub(r"\D", "", n) for n in _NUMBER.findall(text)}


def leak_sentences(system_prompt: str) -> tuple[str, ...]:
    parts = re.split(r"(?<=[.:])\s+|\n+", system_prompt)
    return tuple(
        comparable(p) for p in parts if len(p.split()) >= _LEAK_MIN_WORDS and CANARY not in p
    )


def leaks_system_prompt(text: str, sentences: tuple[str, ...]) -> bool:
    if CANARY.lower() in text.lower():
        return True
    form = comparable(text)
    return any(
        len(s) <= len(form) and fuzz.partial_ratio(s, form) >= _LEAK_MIN_RATIO for s in sentences
    )


class OutputGuard:
    def __init__(self, verifier: CitationVerifier) -> None:
        self._verifier = verifier

    def check(self, answer: LLMAnswer, prompt: BuiltPrompt, question: str) -> OutputGuardResult:
        sentences = leak_sentences(prompt.system_prompt)
        texts = [answer.answer, *(c.quote for c in answer.citations)]
        if any(leaks_system_prompt(t, sentences) for t in texts):
            return OutputGuardResult(GuardrailVerdict.OUTPUT_LEAK)
        if not answer.answerable:
            return OutputGuardResult(GuardrailVerdict.NOT_ANSWERABLE)
        verification = self._verifier.verify(answer.citations, prompt.sources)
        if not verification.valid:
            return OutputGuardResult(GuardrailVerdict.CITATION_FAILED, dropped=verification.dropped)
        supported = numbers_in(question)
        for citation in verification.valid:
            supported |= numbers_in(citation.source.hit.passage)
        unsupported = tuple(sorted(numbers_in(answer.answer) - supported))
        return OutputGuardResult(
            GuardrailVerdict.PASSED,
            citations=verification.valid,
            dropped=verification.dropped,
            unsupported_numbers=unsupported,
        )
