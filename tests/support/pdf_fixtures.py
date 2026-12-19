"""Build PDFs inside the tests, so no binary fixture is committed.

The text is set in Noto Sans (from pymupdf-fonts): the PDF base-14 Helvetica has no glyphs
for ğ, ş, ı and İ, and the extraction test would be testing the font, not the parser.
"""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

REGULAR = "notos"
BOLD = "notosbo"
BODY_SIZE = 11.0
PAGE_WIDTH, PAGE_HEIGHT = 595, 842  # A4 in points
MARGIN = 72


@dataclass(frozen=True)
class Item:
    text: str
    size: float = BODY_SIZE
    bold: bool = False


def heading(text: str, size: float) -> Item:
    return Item(text, size=size, bold=True)


def build_pdf(
    pages: list[list[Item]],
    *,
    running_header: str | None = None,
    page_numbers: bool = False,
    toc: list[list[object]] | None = None,
    page_label: str | None = None,
    page_label_y: float = 0.895,
) -> bytes:
    """``page_label`` (e.g. "Page {n}") is printed at ``page_label_y`` of the page height. The
    default sits where NIST AI 100-1 prints it, well above the outer 7 % margin."""
    document = pymupdf.open()  # type: ignore[no-untyped-call]
    for number, items in enumerate(pages, start=1):
        page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        page.insert_font(fontname=REGULAR, fontbuffer=pymupdf.Font(REGULAR).buffer)
        page.insert_font(fontname=BOLD, fontbuffer=pymupdf.Font(BOLD).buffer)
        if running_header:
            page.insert_text((MARGIN, 30), running_header, fontname=REGULAR, fontsize=9)
        if page_numbers:
            page.insert_text(
                (PAGE_WIDTH / 2, PAGE_HEIGHT - 25), str(number), fontname=REGULAR, fontsize=9
            )
        if page_label:
            page.insert_text(
                (PAGE_WIDTH / 2, PAGE_HEIGHT * page_label_y),
                page_label.format(n=number),
                fontname=REGULAR,
                fontsize=9,
            )
        y = MARGIN
        for item in items:
            rect = pymupdf.Rect(MARGIN, y, PAGE_WIDTH - MARGIN, PAGE_HEIGHT - MARGIN)
            spare = page.insert_textbox(
                rect,
                item.text,
                fontname=BOLD if item.bold else REGULAR,
                fontsize=item.size,
                lineheight=1.25,
            )
            if spare < 0:
                msg = f"text does not fit on page {number}: {item.text[:40]!r}"
                raise ValueError(msg)
            used = rect.height - spare
            y += used + item.size * 1.2  # a blank line between blocks
        document[-1]  # keep mypy quiet about unused page objects
    if toc:
        document.set_toc(toc)
    data: bytes = document.tobytes()
    document.close()
    return data
