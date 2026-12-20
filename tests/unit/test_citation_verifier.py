"""Citation verification (ADR-0005 layer 3), including cross-lingual quotes."""

from __future__ import annotations

import pytest

from documind.schemas.query import LLMCitation
from documind.services.generation.prompt_builder import PromptBuilder, PromptSource
from documind.services.guardrails.citation_verifier import (
    CitationVerifier,
    comparable,
    quote_score,
)
from tests.unit.query_support import EN_HIT, EN_TEXT, NAMES, TR_HIT, TR_TEXT

VERIFIER = CitationVerifier(min_ratio=90, min_quote_chars=12)


def sources() -> dict[str, PromptSource]:
    return PromptBuilder("v1").build("q", [TR_HIT, EN_HIT], NAMES).sources


def cite(source_id: str, quote: str) -> LLMCitation:
    return LLMCitation.model_validate({"source_id": source_id, "quote": quote})


def test_verbatim_quote_is_kept() -> None:
    result = VERIFIER.verify([cite("S1", "toplam yirmidört haftalık süre")], sources())
    assert [c.source.source_id for c in result.valid] == ["S1"]
    assert result.dropped == ()


def test_case_whitespace_and_punctuation_differences_are_tolerated() -> None:
    quote = "KADIN İŞÇİLERİN doğumdan önce  sekiz ve doğumdan sonra onaltı hafta — olmak üzere"
    assert quote_score(quote, TR_TEXT) >= 90
    result = VERIFIER.verify([cite("S1", quote)], sources())
    assert len(result.valid) == 1


def test_invented_quote_is_dropped() -> None:
    result = VERIFIER.verify(
        [cite("S1", "Doğum izni süresi kanunda 72 saat olarak belirlenmiştir.")], sources()
    )
    assert result.valid == ()
    assert [d.reason for d in result.dropped] == ["no_match"]
    assert result.dropped[0].score is not None
    assert result.dropped[0].score < 90


def test_quote_attributed_to_the_wrong_source_is_dropped() -> None:
    result = VERIFIER.verify([cite("S2", "toplam yirmidört haftalık süre")], sources())
    assert [d.reason for d in result.dropped] == ["no_match"]


def test_source_id_must_be_one_that_was_shown() -> None:
    result = VERIFIER.verify([cite("S4", "toplam yirmidört haftalık süre")], sources())
    assert [d.reason for d in result.dropped] == ["unknown_source"]


def test_tiny_quotes_prove_nothing() -> None:
    result = VERIFIER.verify([cite("S1", "sekiz")], sources())
    assert [d.reason for d in result.dropped] == ["too_short"]


def test_duplicates_are_dropped_once_kept() -> None:
    # Python's upper() is not Turkish-aware ("i" -> "I", which folds to "ı"), so the variant
    # differs only in spacing and punctuation.
    quote = "toplam yirmidört haftalık süre"
    variant = "Toplam  yirmidört, haftalık süre."
    result = VERIFIER.verify([cite("S1", quote), cite("S1", variant)], sources())
    assert len(result.valid) == 1
    assert [d.reason for d in result.dropped] == ["duplicate"]


def test_quote_longer_than_its_source_cannot_smuggle_extra_text() -> None:
    # partial_ratio would align the whole chunk inside this quote and score 100.
    smuggled = TR_TEXT + " Ayrıca işveren 72 saat içinde bildirim yapmak zorundadır ve bu süre"
    assert quote_score(smuggled, TR_TEXT) < 90
    result = VERIFIER.verify([cite("S1", smuggled)], sources())
    assert result.valid == ()


# ------------------------------------------------------------------ cross-lingual (TR -> EN)


def test_translated_quote_is_dropped() -> None:
    """A Turkish question over an English document: the answer is Turkish, but a quote
    translated into Turkish cannot be verified against the English chunk."""
    translated = "Güvenilir yapay zekâ sistemlerinin özellikleri: geçerli ve güvenilir, emniyetli"
    result = VERIFIER.verify([cite("S2", translated)], sources())
    assert result.valid == ()
    assert result.dropped[0].reason == "no_match"


def test_quote_in_the_source_language_passes() -> None:
    original = "valid and reliable, safe, secure and resilient, accountable and transparent"
    result = VERIFIER.verify([cite("S2", original)], sources())
    assert [c.source.source_id for c in result.valid] == ["S2"]


@pytest.mark.parametrize(
    ("a", "b"),
    [("İŞÇİ", "işçi"), ("IŞIK", "ışık"), ("privacy-enhanced", "privacy enhanced")],
)
def test_comparable_form_uses_the_shared_text_folding(a: str, b: str) -> None:
    assert comparable(a) == comparable(b)


def test_matching_uses_the_header_too() -> None:
    assert quote_score("3 AI Risks and Trustworthiness", EN_HIT.passage) == 100
    assert EN_TEXT in EN_HIT.passage
