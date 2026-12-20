"""Citation verification (ADR-0005, layer 3).

A citation is kept only if

1. its ``source_id`` is one of the sources actually shown to the model,
2. its quote has at least ``CITATION_MIN_QUOTE_CHARS`` characters after normalisation, and
3. the quote occurs in that source: ``rapidfuzz.partial_ratio >= CITATION_MIN_RATIO``.

Both sides are normalised the same way: ``match_key`` (NFKC, Turkish case folding, collapsed
whitespace; the same function the eval relevance rule uses, ADR-0013) and then punctuation is
replaced by spaces, because models re-punctuate quotes and PDFs hyphenate words.

``partial_ratio`` aligns the *shorter* string inside the longer one. A "quote" longer than its
source would therefore be scored by how well the *source* fits inside the quote, so a quote that
copies the whole chunk and appends an invented sentence would score 100. Such quotes are scored
with the plain ``ratio`` instead, which penalises the extra text.

A translated quote does not match the source and is dropped, which is why the prompt insists on
verbatim quotes in the source language.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz

from documind.domain.text import match_key, strip_punctuation
from documind.schemas.query import LLMCitation
from documind.services.generation.prompt_builder import PromptSource


@dataclass(frozen=True, slots=True)
class VerifiedCitation:
    source: PromptSource
    quote: str
    score: float


@dataclass(frozen=True, slots=True)
class DroppedCitation:
    source_id: str
    quote: str
    reason: str  # "unknown_source" | "too_short" | "no_match" | "duplicate"
    score: float | None = None


@dataclass(frozen=True, slots=True)
class VerificationResult:
    valid: tuple[VerifiedCitation, ...]
    dropped: tuple[DroppedCitation, ...]


def comparable(text: str) -> str:
    return strip_punctuation(match_key(text))


def quote_score(quote: str, source_text: str) -> float:
    q, s = comparable(quote), comparable(source_text)
    if not q or not s:
        return 0.0
    scorer = fuzz.partial_ratio if len(q) <= len(s) else fuzz.ratio
    return float(scorer(q, s))


class CitationVerifier:
    def __init__(self, *, min_ratio: float, min_quote_chars: int) -> None:
        self._min_ratio = min_ratio
        self._min_quote_chars = min_quote_chars

    def verify(
        self, citations: Sequence[LLMCitation], sources: Mapping[str, PromptSource]
    ) -> VerificationResult:
        valid: list[VerifiedCitation] = []
        dropped: list[DroppedCitation] = []
        seen: set[tuple[str, str]] = set()
        for citation in citations:
            source = sources.get(citation.source_id)
            key = (citation.source_id, comparable(citation.quote))
            if source is None:
                dropped.append(
                    DroppedCitation(citation.source_id, citation.quote, "unknown_source")
                )
            elif len(key[1]) < self._min_quote_chars:
                dropped.append(DroppedCitation(citation.source_id, citation.quote, "too_short"))
            elif key in seen:
                dropped.append(DroppedCitation(citation.source_id, citation.quote, "duplicate"))
            else:
                score = quote_score(citation.quote, source.hit.passage)
                if score >= self._min_ratio:
                    seen.add(key)
                    valid.append(VerifiedCitation(source, citation.quote, score))
                else:
                    dropped.append(
                        DroppedCitation(citation.source_id, citation.quote, "no_match", score)
                    )
        return VerificationResult(valid=tuple(valid), dropped=tuple(dropped))
