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


def cover_page_pdf() -> bytes:
    """Mimics the İş Kanunu front page: bold labels and values in tab-aligned columns on one
    row (PyMuPDF returns them as separate lines), then the first chapter."""
    from tests.support.pdf_fixtures import BOLD, REGULAR

    document = pymupdf.open()  # type: ignore[no-untyped-call]
    page = document.new_page(width=595, height=842)
    page.insert_font(fontname=REGULAR, fontbuffer=pymupdf.Font(REGULAR).buffer)
    page.insert_font(fontname=BOLD, fontbuffer=pymupdf.Font(BOLD).buffer)

    def row(y: float, *cells: tuple[float, str], bold: bool = True) -> None:
        for x, text in cells:
            page.insert_text((x, y), text, fontname=BOLD if bold else REGULAR, fontsize=12)

    row(80, (250, "İŞ KANUNU"))
    row(112, (106, "Kanun Numarası"), (255, ": 4857"))
    row(129, (106, "Kabul Tarihi"), (255, ": 22/5/2003"))
    row(146, (106, "Yayımlandığı Resmî Gazete : Tarih: 10/6/2003"), (376, "Sayı: 25134"))
    row(163, (106, "Yayımlandığı Düstur"), (255, ": Tertip: 5"), (376, "Cilt: 42"))
    row(196, (250, "BİRİNCİ BÖLÜM"))
    row(213, (250, "Genel Hükümler"))
    row(230, (106, "Amaç ve kapsam"))
    body = (
        "Bu Kanunun amacı işverenler ile bir iş sözleşmesine dayanarak çalıştırılan işçilerin "
        "çalışma şartları ve çalışma ortamına ilişkin hak ve sorumluluklarını düzenlemektir."
    )
    page.insert_textbox(
        pymupdf.Rect(72, 240, 523, 560), (body + " ") * 6, fontname=REGULAR, fontsize=12
    )
    data: bytes = document.tobytes()
    document.close()
    return data


def test_front_page_key_value_rows_are_not_headings() -> None:
    """Regression (Phase 2 report): "Kanun Numarası", "Kabul Tarihi" and "Yayımlandığı Düstur"
    were H2 headings above the first chapter."""
    blocks = parse_pdf(cover_page_pdf()).blocks
    headings = [(b.text, b.heading_level) for b in blocks if b.is_heading]
    assert headings == [
        ("İŞ KANUNU", 1),
        ("BİRİNCİ BÖLÜM", 1),
        ("Genel Hükümler", 2),
        ("Amaç ve kapsam", 3),
    ]
    body = " ".join(b.text for b in blocks if not b.is_heading)
    assert "Kanun Numarası : 4857" in body  # the row is re-joined into one line
    assert "Yayımlandığı Düstur : Tertip: 5 Cilt: 42" in body


def test_heading_without_any_body_text_is_demoted() -> None:
    data = build_pdf(
        [
            [
                heading("Ana Başlık", 18),
                Item("Gövde metni burada yer alır ve başlığın altında durur."),
                heading("Boş Alt Başlık", 14),  # directly followed by a higher-level heading
                heading("Son Başlık", 18),
                Item("Son başlığın gövde metni."),
                heading("Sondaki Başlık", 14),  # nothing after it at all
            ]
        ]
    )
    blocks = parse_pdf(data).blocks
    assert [(b.text, b.heading_level) for b in blocks if b.is_heading] == [
        ("Ana Başlık", 1),
        ("Son Başlık", 1),
    ]
    texts = [b.text for b in blocks]
    assert "Boş Alt Başlık" in texts  # kept as text, not lost
    assert "Sondaki Başlık" in texts


def test_numbered_clause_line_starts_a_paragraph_and_is_never_a_heading() -> None:
    data = build_pdf(
        [
            [
                heading("Geçici Hükümler", 15),
                Item(
                    "Birinci geçici maddenin son cümlesi burada biter.\n"
                    "Geçici Madde 3 - 1475 sayılı Kanuna göre alınan kararlar geçerlidir."
                ),
                Item("Madde 116 - (Mülga hüküm notu ile ilgili olup", bold=True),
                Item("Gövde metni devam eder ve paragraf burada tamamlanır."),
            ]
        ]
    )
    blocks = parse_pdf(data).blocks
    texts = [b.text for b in blocks]
    assert any(t.startswith("Geçici Madde 3 - 1475") for t in texts)
    assert "Birinci geçici maddenin son cümlesi burada biter." in texts
    assert [b.text for b in blocks if b.is_heading] == ["Geçici Hükümler"]


# --- bookmarks without/with enumeration, wrong bookmark pages, page labels (NIST layouts) ---


def nist_like_pdf(toc: list[list[object]]) -> bytes:
    return build_pdf(
        [
            [Item("Cover page text of the publication."), Item("Table of Contents text.")],
            [Item("Further front matter that has no heading at all.")],
            [Item("Executive Summary"), Item("The summary explains the framework.")],
            [Item("1. Framing Risk"), Item("Risk framing text."), Item("1.1 Understanding Risks")],
            [Item("Understanding risks text."), Item("Map"), Item("Mapping body text here.")],
        ],
        toc=toc,
        page_label="Page {n}",
    )


def _headings(data: bytes) -> list[tuple[str, int | None, int]]:
    return [(b.text, b.heading_level, b.page) for b in parse_pdf(data).blocks if b.is_heading]


def test_bookmarks_match_numbered_headings_and_survive_wrong_pages() -> None:
    data = nist_like_pdf(
        [
            [1, "Executive Summary", 1],  # wrong page: the text is on page 3
            [1, "Framing Risk", 4],  # bookmark without the "1." of the text
            [2, "Understanding Risks", 4],
            [2, "Map", 1],  # one word, wrong page: must NOT be searched for elsewhere
        ]
    )
    assert _headings(data) == [
        ("Executive Summary", 1, 3),
        ("1. Framing Risk", 1, 4),
        ("1.1 Understanding Risks", 2, 4),
    ]


def test_bookmarks_that_carry_the_enumeration_still_match() -> None:
    data = nist_like_pdf([[1, "1. Framing Risk", 4], [2, "1.1. Understanding Risks", 4]])
    assert [h[0] for h in _headings(data)] == ["1. Framing Risk", "1.1 Understanding Risks"]


def test_bookmarks_that_do_not_describe_the_text_fall_back_to_styles() -> None:
    data = build_pdf(
        [
            [heading("Real Heading", 16), Item("Body text under the real heading.")],
            [heading("Second Heading", 16), Item("More body text follows here.")],
        ],
        toc=[
            [1, "Title Nowhere In Text", 1],
            [1, "Another Missing Title", 2],
            [1, "Real Heading", 1],
        ],
    )
    assert [h[0] for h in _headings(data)] == ["Real Heading", "Second Heading"]


def test_page_labels_above_the_narrow_margin_are_dropped() -> None:
    document = parse_pdf(nist_like_pdf([[1, "Framing Risk", 4], [2, "Understanding Risks", 4]]))
    text = " ".join(b.text for b in document.blocks)
    assert "Page " not in text
    # The continuation across pages 4-5 is not interrupted by the footer either.
    assert "Understanding risks text." in text
