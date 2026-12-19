from __future__ import annotations

from itertools import pairwise

import pytest

from documind.domain.entities import ParsedDocument, TextBlock
from documind.services.ingestion.chunker import chunk_document, split_sentences


def words(text: str) -> int:
    return len(text.split())


def chunk(blocks: list[TextBlock], *, target: int = 40, overlap: float = 0.15) -> list:  # type: ignore[type-arg]
    document = ParsedDocument(page_count=max(b.last_page for b in blocks), blocks=tuple(blocks))
    return chunk_document(document, count_tokens=words, target_tokens=target, overlap_ratio=overlap)


def sentence(n: int, length: int = 10) -> str:
    # Capitalised first word: the splitter only breaks before an upper-case letter or digit.
    return f"Cümle{n} " + " ".join([f"kelime{n}"] * (length - 2)) + f" son{n}."


def test_heading_chain_becomes_section_path() -> None:
    chunks = chunk(
        [
            TextBlock("BİRİNCİ BÖLÜM", 1, heading_level=1),
            TextBlock("Genel Hükümler", 1, heading_level=2),
            TextBlock("Amaç ve kapsam", 1, heading_level=3),
            TextBlock("Bu Kanunun amacı çalışma koşullarını düzenlemektir.", 1),
            TextBlock("Tanımlar", 2, heading_level=3),
            TextBlock("İşçi, bir iş sözleşmesine dayanarak çalışan kişidir.", 2),
            TextBlock("İKİNCİ BÖLÜM", 3, heading_level=1),
            TextBlock("Fesih hükümleri burada yer alır.", 3),
        ]
    )
    assert [c.section_path for c in chunks] == [
        "BİRİNCİ BÖLÜM > Genel Hükümler > Amaç ve kapsam",
        "BİRİNCİ BÖLÜM > Genel Hükümler > Tanımlar",  # a sibling replaces, not appends
        "İKİNCİ BÖLÜM",  # a new H1 resets the whole stack
    ]
    assert [c.index for c in chunks] == [0, 1, 2]


def test_embed_text_carries_the_contextual_header_but_content_does_not() -> None:
    [only] = chunk([TextBlock("Tanımlar", 1, heading_level=2), TextBlock("İşçi kimdir.", 1)])
    assert only.content == "İşçi kimdir."
    assert only.embed_text == "Tanımlar\n\nİşçi kimdir."


def test_chunk_spanning_a_page_break_records_both_pages() -> None:
    chunks = chunk(
        [
            TextBlock("Bölüm", 4, heading_level=1),
            TextBlock("Sayfa dört sonundaki paragraf.", 4),
            TextBlock("Önceki sayfadan devam eden paragraf", 4, page_end=5),
            TextBlock("Beşinci sayfadaki paragraf.", 5),
        ]
    )
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (4, 5)


def test_long_section_is_split_with_sentence_overlap_inside_the_section() -> None:
    # 24 five-word sentences; the overlap budget is int(40 * 0.15) = 6 tokens = one sentence.
    paragraph = " ".join(sentence(i, 5) for i in range(24))
    chunks = chunk([TextBlock("Uzun", 1, heading_level=1), TextBlock(paragraph, 1)], target=40)
    assert len(chunks) >= 3
    assert all(c.token_count <= 40 for c in chunks)
    for previous, current in pairwise(chunks):
        last_sentence = split_sentences(previous.content)[-1]
        assert current.content.startswith(last_sentence)
    # Every sentence appears somewhere: nothing is lost by splitting.
    joined = " ".join(c.content for c in chunks)
    assert all(f"son{i}." in joined for i in range(24))


def test_sentence_longer_than_the_overlap_budget_is_not_carried_over() -> None:
    paragraph = " ".join(sentence(i) for i in range(8))  # 10-word sentences > 6-token budget
    chunks = chunk([TextBlock(paragraph, 1)], target=40)
    assert sum(c.token_count for c in chunks) == 80


def test_overlap_never_crosses_a_section_boundary() -> None:
    chunks = chunk(
        [
            TextBlock("A", 1, heading_level=1),
            TextBlock(" ".join(sentence(i) for i in range(6)), 1),
            TextBlock("B", 2, heading_level=1),
            TextBlock(sentence(99), 2),
        ],
        target=40,
    )
    first_b = next(c for c in chunks if c.section_path == "B")
    assert first_b.content == sentence(99)


def test_zero_overlap_produces_disjoint_chunks() -> None:
    paragraph = " ".join(sentence(i) for i in range(8))
    chunks = chunk([TextBlock(paragraph, 1)], target=40, overlap=0.0)
    assert sum(c.token_count for c in chunks) == 80


def test_oversized_sentence_is_hard_split_on_words() -> None:
    chunks = chunk([TextBlock(" ".join(["uzunkelime"] * 95), 1)], target=40, overlap=0.0)
    assert [c.token_count for c in chunks] == [40, 40, 15]


def test_paragraph_boundary_is_preferred_over_filling_to_the_limit() -> None:
    first = " ".join(sentence(i) for i in range(3))  # 30 words
    second = " ".join(sentence(i) for i in range(10, 13))  # 30 words, would overflow
    chunks = chunk([TextBlock(first, 1), TextBlock(second, 1)], target=40, overlap=0.0)
    assert [c.content for c in chunks] == [first, second]


def test_short_paragraphs_are_packed_together() -> None:
    chunks = chunk([TextBlock("Bir.", 1), TextBlock("İki.", 1), TextBlock("Üç.", 2)])
    assert len(chunks) == 1
    assert chunks[0].content == "Bir.\n\nİki.\n\nÜç."
    assert chunks[0].section_path is None
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


@pytest.mark.parametrize(
    "blocks",
    [
        [],
        [TextBlock("Sadece Başlık", 1, heading_level=1)],
        [TextBlock("   ", 1)],
    ],
)
def test_empty_or_heading_only_document_gives_no_chunks(blocks: list[TextBlock]) -> None:
    document = ParsedDocument(page_count=1, blocks=tuple(blocks))
    assert chunk_document(document, count_tokens=words, target_tokens=40, overlap_ratio=0.15) == []


def test_very_short_document_is_one_chunk() -> None:
    [only] = chunk([TextBlock("Kısa.", 1)])
    assert only.content == "Kısa."
    assert only.token_count == 1


def test_sentence_splitter_keeps_abbreviations_and_turkish_capitals() -> None:
    text = "Bkz. md. 17 hükmü geçerlidir. İşçi bildirir. Ücret ödenir! Çalışma biter? Son."
    assert split_sentences(text) == [
        "Bkz. md. 17 hükmü geçerlidir.",
        "İşçi bildirir.",
        "Ücret ödenir!",
        "Çalışma biter?",
        "Son.",
    ]


def test_invalid_target_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        chunk([TextBlock("x", 1)], target=0)
