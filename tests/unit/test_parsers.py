from __future__ import annotations

import pymupdf
import pytest

from documind.core.errors import PermanentIngestionError
from documind.domain.entities import DocumentType
from documind.services.ingestion.parsers import parse, parse_markdown, parse_pdf
from tests.support.pdf_fixtures import Item, build_pdf, heading

TURKISH = "İşçi ve işveren; ücret, ılık öğle ışığı, çağrı, şüphe ve Iğdır."


def turkish_pdf() -> bytes:
    return build_pdf(
        [
            [
                heading("İŞ GÜVENLİĞİ REHBERİ", 20),
                heading("Birinci Bölüm", 15),
                heading("Genel Hükümler", 13),
                Item(TURKISH),
                Item("Sözleşmenin feshi halinde işçiye bildirim yapılır ve"),
            ],
            [
                Item("ihbar süresi işlemeye başlar. Şüphe halinde işçi lehine yorum yapılır."),
                heading("İkinci Bölüm", 15),
                Item("Çalışma süreleri haftada en çok kırk beş saattir."),
            ],
            [heading("Üçüncü Bölüm", 15), Item("Ücret Türk parası ile ödenir.")],
        ],
        running_header="Çalışma Rehberi 2026",
        page_numbers=True,
    )


def test_pdf_turkish_text_survives_extraction() -> None:
    document = parse_pdf(turkish_pdf())
    texts = [b.text for b in document.blocks]
    assert TURKISH in texts
    assert "İŞ GÜVENLİĞİ REHBERİ" in texts
    assert "Üçüncü Bölüm" in texts
    assert "\ufffd" not in "".join(texts)


def test_pdf_heading_levels_follow_font_size() -> None:
    document = parse_pdf(turkish_pdf())
    headings = [(b.text, b.heading_level, b.page) for b in document.blocks if b.is_heading]
    assert headings == [
        ("İŞ GÜVENLİĞİ REHBERİ", 1, 1),
        ("Birinci Bölüm", 2, 1),
        ("Genel Hükümler", 3, 1),
        ("İkinci Bölüm", 2, 2),
        ("Üçüncü Bölüm", 2, 3),
    ]


def test_pdf_paragraph_continued_on_next_page_is_merged() -> None:
    document = parse_pdf(turkish_pdf())
    [merged] = [b for b in document.blocks if b.page_end is not None]
    assert (merged.page, merged.page_end) == (1, 2)
    assert merged.text == (
        "Sözleşmenin feshi halinde işçiye bildirim yapılır ve ihbar süresi işlemeye başlar. "
        "Şüphe halinde işçi lehine yorum yapılır."
    )


def test_pdf_running_headers_and_page_numbers_are_dropped() -> None:
    document = parse_pdf(turkish_pdf())
    assert document.page_count == 3
    texts = [b.text for b in document.blocks]
    assert "Çalışma Rehberi 2026" not in texts
    assert not any(t.strip().isdigit() for t in texts)


def test_pdf_outline_takes_precedence_over_style() -> None:
    data = build_pdf(
        [
            [Item("Giriş Bölümü"), Item("Gövde metni burada yer alır.")],
            [Item("Alt Başlık"), Item("Başka bir gövde metni.")],
        ],
        toc=[[1, "Giriş Bölümü", 1], [2, "Alt Başlık", 2]],
    )
    headings = [(b.text, b.heading_level) for b in parse_pdf(data).blocks if b.is_heading]
    assert headings == [("Giriş Bölümü", 1), ("Alt Başlık", 2)]


def test_corrupt_pdf_is_a_permanent_error() -> None:
    with pytest.raises(PermanentIngestionError):
        parse_pdf(b"%PDF-1.7 this is not really a pdf")


def test_encrypted_pdf_is_a_permanent_error() -> None:
    document = pymupdf.open()  # type: ignore[no-untyped-call]
    document.new_page().insert_text((72, 72), "gizli")
    data = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="parola", owner_pw="sahip"
    )
    with pytest.raises(PermanentIngestionError, match="encrypted"):
        parse_pdf(data)


def test_markdown_heading_hierarchy_and_turkish_text() -> None:
    text = (
        "# İş Kanunu\n\nGiriş metni.\n\n## Fesih\n\nIşık ılık; şüphe çağrı.\n"
        "ikinci satır aynı paragrafta.\n\n```\n# kod değil başlık\n```\n\nAlt\n---\n\nSon.\n"
    )
    blocks = parse_markdown(text).blocks
    assert [(b.text, b.heading_level) for b in blocks] == [
        ("İş Kanunu", 1),
        ("Giriş metni.", None),
        ("Fesih", 2),
        ("Işık ılık; şüphe çağrı.\nikinci satır aynı paragrafta.", None),
        ("```\n# kod değil başlık\n```", None),  # fenced: kept as text, never a heading
        ("Alt", 2),
        ("Son.", None),
    ]
    assert {b.page for b in blocks} == {1}


def test_markdown_dispatch_rejects_invalid_utf8() -> None:
    with pytest.raises(PermanentIngestionError, match="UTF-8"):
        parse(b"# Ba\xfcl\xfck", DocumentType.MARKDOWN)


def test_markdown_dispatch_strips_bom() -> None:
    blocks = parse("\ufeff# Başlık\n\nMetin.".encode(), DocumentType.MARKDOWN).blocks
    assert blocks[0].text == "Başlık"
