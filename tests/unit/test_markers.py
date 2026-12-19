from __future__ import annotations

import pytest

from documind.core.errors import InvalidInputError
from documind.domain.entities import ParsedDocument, TextBlock
from documind.services.ingestion.chunker import ChunkingRules, chunk_document
from documind.services.ingestion.markers import (
    DEFAULT_STRUCTURAL_MARKERS,
    compile_markers,
    marker_label,
    validate_marker_patterns,
)

DEFAULTS = compile_markers(DEFAULT_STRUCTURAL_MARKERS)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Madde 7 - İşveren, işçiye…", "Madde 7"),
        ("MADDE 17 – (Değişik: 2008) Bildirim", "MADDE 17"),
        ("GEÇİCİ MADDE 1 - Bu Kanunun yürürlüğe girdiği", "GEÇİCİ MADDE 1"),
        ("Geçici Madde 3 - 1475 sayılı Kanuna göre", "Geçici Madde 3"),
        ("Ek Madde 2 - (Ek: 2016) Kamu", "Ek Madde 2"),
        ("EK MADDE 2 - Kamu", "EK MADDE 2"),
        ("Article 5. Controllers shall", "Article 5"),
        ("Madde 18-(Değişik) Otuz", "Madde 18"),  # dash glued to the number
    ],
)
def test_default_markers_match_in_original_spelling(text: str, expected: str) -> None:
    assert marker_label(text, DEFAULTS, "tr") == expected


@pytest.mark.parametrize(
    "text",
    [
        "Maddeler aşağıda sayılmıştır.",
        "Bu maddede belirtilen 7 gün",
        "Bu Kanunun 17 nci maddesi",
        "İşçi, Madde 7 uyarınca bildirir.",  # only at the start of a paragraph
        "Articles 5 to 9",
    ],
)
def test_non_markers(text: str) -> None:
    assert marker_label(text, DEFAULTS, "tr") is None


def test_folding_keeps_dotted_and_dotless_i_apart_unlike_ignorecase() -> None:
    import re

    # re.IGNORECASE treats i, ı, I and İ as one letter: "ilik" (marrow) matches "ILIK" (warm).
    assert re.match(r"^ilik", "ILIK", re.IGNORECASE) is not None
    warm = compile_markers([r"^ılık\s+\d+"])
    marrow = compile_markers([r"^ilik\s+\d+"])
    assert marker_label("ILIK 3 - x", warm, "tr") == "ILIK 3"
    assert marker_label("ILIK 3 - x", marrow, "tr") is None
    assert marker_label("GEÇİCİ MADDE 1 - x", DEFAULTS, "tr") == "GEÇİCİ MADDE 1"
    assert marker_label("GEÇİCİ MADDE 1 - x", DEFAULTS, "neutral") == "GEÇİCİ MADDE 1"


@pytest.mark.parametrize(
    ("patterns", "message"),
    [
        ([r"^Madde\s+\d+"], "lower case"),
        ([r"^madde\s+(\d+"], "not a valid regular expression"),
        ([""], "1-200 characters"),
        ([r"^x"] * 11, "at most 10"),
    ],
)
def test_invalid_patterns_are_rejected(patterns: list[str], message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        validate_marker_patterns(patterns)


def test_escapes_with_capitals_are_allowed() -> None:
    assert validate_marker_patterns([r"^bölüm\s+\S+\W"]) == (r"^bölüm\s+\S+\W",)


def words(text: str) -> int:
    return len(text.split())


def chunk(blocks: list[TextBlock], markers: tuple[str, ...] = DEFAULT_STRUCTURAL_MARKERS) -> list:  # type: ignore[type-arg]
    return chunk_document(
        ParsedDocument(page_count=max(b.last_page for b in blocks), blocks=tuple(blocks)),
        count_tokens=words,
        target_tokens=40,
        overlap_ratio=0.15,
        rules=ChunkingRules(compile_markers(markers), "tr"),
    )


def sentence(n: int) -> str:
    return f"Cümle{n} " + " ".join([f"kelime{n}"] * 8) + f" son{n}."


def test_every_chunk_of_a_split_article_carries_its_number() -> None:
    long_article = "Madde 7 - " + " ".join(sentence(i) for i in range(12))
    chunks = chunk(
        [
            TextBlock("BİRİNCİ BÖLÜM", 1, heading_level=1),
            TextBlock("Geçici iş ilişkisi", 1, heading_level=2),
            TextBlock(long_article, 1, page_end=2),
            TextBlock("Devamı olan ikinci fıkra. " + sentence(99), 2),
            TextBlock("Madde 8 - Sonraki madde.", 2),
        ]
    )
    article_7 = [c for c in chunks if c.section_path.endswith("Madde 7")]
    assert len(article_7) >= 3  # the article really was split
    assert {c.section_path for c in article_7} == {"BİRİNCİ BÖLÜM > Geçici iş ilişkisi > Madde 7"}
    assert "Devamı olan ikinci fıkra" in article_7[-1].content  # the next paragraph stays
    assert chunks[-1].section_path == "BİRİNCİ BÖLÜM > Geçici iş ilişkisi > Madde 8"
    assert "Madde 7" in article_7[-1].embed_text  # contextual header carries the number


def test_marker_resets_at_the_next_heading() -> None:
    chunks = chunk(
        [
            TextBlock("A", 1, heading_level=1),
            TextBlock("Madde 1 - Bir.", 1),
            TextBlock("B", 1, heading_level=1),
            TextBlock("Başlıksız devam eden paragraf.", 1),
        ]
    )
    assert [c.section_path for c in chunks] == ["A > Madde 1", "B"]


def test_ek_and_gecici_madde_become_section_levels() -> None:
    chunks = chunk(
        [
            TextBlock("Geçici hükümler", 1, heading_level=1),
            TextBlock("GEÇİCİ MADDE 1 - Birinci geçici.", 1),
            TextBlock("Ek Madde 2 - Ek madde metni.", 1),
        ]
    )
    assert [c.section_path for c in chunks] == [
        "Geçici hükümler > GEÇİCİ MADDE 1",
        "Geçici hükümler > Ek Madde 2",
    ]


def test_marker_without_any_heading_and_markers_disabled() -> None:
    blocks = [TextBlock("Article 3 - Scope.", 1), TextBlock("Article 4 - Terms.", 1)]
    assert [c.section_path for c in chunk(blocks)] == ["Article 3", "Article 4"]
    assert [c.section_path for c in chunk(blocks, markers=())] == [None]
