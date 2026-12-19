"""Which chunks count as relevant for a question (ADR-0013).

Gold labels are written against the *document* (document, pages, evidence), not against chunk
ids. Chunk ids change on every re-ingestion and chunk boundaries change with every chunker
tweak, so chunk-id labels would silently rot. A chunk is relevant to a gold entry when

1. it comes from the same document,
2. its page range overlaps the gold pages, and
3. the evidence fuzzy-matches inside the chunk: ``partial_ratio >= 85`` after normalisation.

(3) matters: a long page holds several chunks, and only the one carrying the evidence is a hit.
The fuzzy match tolerates line-break hyphenation, footnote markers and whitespace differences
between the PDF text and the chunk text.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from rapidfuzz import fuzz

from documind.domain.text import fold_case, normalize

MIN_PARTIAL_RATIO = 85.0


@dataclass(frozen=True, slots=True)
class GoldEvidence:
    document: str
    pages: tuple[int, ...]
    evidence: str


def canonical(text: str) -> str:
    """Comparison form. Turkish folding is applied to every language: it runs on both sides of
    each comparison, so English "I" -> "ı" is harmless, and Turkish "İ"/"I" fold correctly."""
    return " ".join(fold_case(normalize(text), "tr").split())


def evidence_score(evidence: str, chunk_text: str) -> float:
    return float(fuzz.partial_ratio(canonical(evidence), canonical(chunk_text)))


def matches(
    gold: GoldEvidence, *, document: str, page_start: int, page_end: int, text: str
) -> bool:
    if document != gold.document:
        return False
    if not any(page_start <= page <= page_end for page in gold.pages):
        return False
    return evidence_score(gold.evidence, text) >= MIN_PARTIAL_RATIO


def matched_gold(
    golds: Iterable[GoldEvidence], *, document: str, page_start: int, page_end: int, text: str
) -> list[int]:
    """Indexes of the gold entries this chunk satisfies (used for coverage-based metrics)."""
    return [
        i
        for i, gold in enumerate(golds)
        if matches(gold, document=document, page_start=page_start, page_end=page_end, text=text)
    ]
