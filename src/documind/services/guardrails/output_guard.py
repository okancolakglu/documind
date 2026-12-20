"""Output guard (ADR-0005): what may leave the system after the LLM answered.

Checks, in this order:

1. **System-prompt leak.** The canary token, or a whole rule sentence of the system prompt, in
   the answer or a quote -> ``OUTPUT_LEAK``. Prompt-extraction attempts that got past the input
   guard end here.
2. **``answerable``.** ``false`` -> ``NOT_ANSWERABLE``; any citations are ignored.
3. **Citations.** Verified with ``CitationVerifier``; invalid ones are dropped. Answerable but
   no valid citation left -> ``CITATION_FAILED``. An unsupported answer becomes a refusal.
4. **Numeric consistency.** Every number in the answer must occur in a cited source, as digits
   or as words ("270" = "ikiyüzyetmiş"; ``documind.domain.text.parse_numbers``). Otherwise
   -> ``NUMERIC_MISMATCH`` with the offending numbers. The orchestrator gives the model one
   repair turn that names them; a second mismatch is refused.

   A verified citation proves the quote, not the answer around it (qa_v1 q16: a genuine quote
   of "ikiyüzyetmiş saat" next to an answer saying 260). The allowed numbers are those of the
   **cited** chunks (content, section path, document name), not of the question: a user who
   asks "is it 260 hours?" must not get "yes, 260" through because the number was in the
   question. A derived number (8 + 16 = 24) is not in the sources either. Flagging it is
   deliberate and conservative; the repair turn lets the model quote the source's own total
   or drop the computation (ADR-0005).

Schema validity is checked before this guard: the provider validates the output against the
Pydantic schema (one repair turn, then ``SCHEMA_INVALID``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from documind.domain.entities import GuardrailVerdict
from documind.domain.text import format_number, parse_numbers
from documind.schemas.query import LLMAnswer
from documind.services.generation.prompt_builder import CANARY, BuiltPrompt
from documind.services.guardrails.citation_verifier import (
    CitationVerifier,
    DroppedCitation,
    VerifiedCitation,
    comparable,
)

_LEAK_MIN_WORDS = 8
_LEAK_MIN_RATIO = 90.0


@dataclass(frozen=True, slots=True)
class OutputGuardResult:
    verdict: GuardrailVerdict
    citations: tuple[VerifiedCitation, ...] = ()
    dropped: tuple[DroppedCitation, ...] = ()
    unsupported_numbers: tuple[str, ...] = ()


def unsupported_numbers(answer: str, sources: list[str]) -> tuple[str, ...]:
    """Numbers of ``answer`` (strict parse) found in none of ``sources`` (lenient parse)."""
    allowed = frozenset().union(*(parse_numbers(s, lenient=True) for s in sources))
    missing = parse_numbers(answer, lenient=False) - allowed
    return tuple(format_number(v) for v in sorted(missing))


def cited_source_texts(citations: tuple[VerifiedCitation, ...]) -> list[str]:
    """What a cited number may come from: chunk text with its section path, and the document
    name ("is_kanunu_4857.pdf"). Each source once."""
    seen: dict[str, str] = {}
    for c in citations:
        seen.setdefault(
            c.source.source_id, f"{c.source.document_name or ''}\n{c.source.hit.passage}"
        )
    return list(seen.values())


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
        unsupported = unsupported_numbers(answer.answer, cited_source_texts(verification.valid))
        return OutputGuardResult(
            GuardrailVerdict.NUMERIC_MISMATCH if unsupported else GuardrailVerdict.PASSED,
            citations=verification.valid,
            dropped=verification.dropped,
            unsupported_numbers=unsupported,
        )
