"""PDF parser (PyMuPDF): page-by-page text with heading detection.

Headings come from one of two sources:

1. **The PDF outline (TOC / bookmarks)**, when present. It is authored metadata, so it is the
   most reliable source. A block whose text equals a TOC title on that page becomes a heading
   at the TOC level.
2. **A style heuristic** otherwise. The body font size is the most common size, weighted by
   character count. A short block (no trailing sentence punctuation, contains a letter) is a
   heading if its font is clearly larger than the body, or if it is entirely bold at body size.
   Larger sizes give higher levels. A run of consecutive headings with no body text between
   them is nested ("BİRİNCİ BÖLÜM > Genel Hükümler > Amaç"). A heading that stands alone after
   body text is treated as a sibling of the previous deepest heading.

Running headers/footers (the same text in the top or bottom margin of most pages) and page
numbers are dropped. A paragraph that continues on the next page is merged into one block, so
chunks carry the right page range. Text is NFKC-normalised, which also resolves ligatures such
as "ﬁ".

License note: PyMuPDF is AGPL-3.0 (see ADR-0003).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import pymupdf

from documind.core.errors import PermanentIngestionError
from documind.domain.entities import ParsedDocument, TextBlock
from documind.domain.text import fold_case, normalize

_BOLD_FLAG = 16
_BOLD_FONT = re.compile(r"bold|black|heavy|semibold|demi", re.IGNORECASE)
_LARGER_FACTOR = 1.15
_MAX_HEADING_CHARS = 120
_MAX_LEVEL = 6
_MARGIN_RATIO = 0.07  # bare page numbers are only trusted this close to the edge
# Running headers/footers are found by repetition. They are searched for in a wider band,
# because some layouts put the footer well above the edge (NIST AI 100-1: "Page 12" at 0.89).
_REPEAT_BAND = 0.15
_TOC_MIN_MATCH_SHARE = 0.5  # below this the bookmarks do not describe the text: use styles
# Only titles of 2+ words and 12+ letters are searched for beyond their bookmark page.
_TOC_FORWARD_MIN_WORDS = 2
_TOC_FORWARD_MIN_KEY = 12
_BOLD_RULE_MAX_SHARE = 0.35  # if most text is bold, boldness says nothing about headings
_SAME_ROW_TOLERANCE = 1.5  # points: line fragments this close vertically share one row
_SUPERSCRIPT_FLAG = 1
# "Madde 14 - ...", "Geçici Madde 3 – ...", "Article 5 - ...": one or two words, a number, a dash.
_NUMBERED_CLAUSE = re.compile(r"^(?:[^\W\d_]+\s+){1,2}\d+\s*[-–—]\s")
_PAGE_NUMBER = re.compile(
    r"^\s*(?:(?:page|sayfa)\s*)?(?:\d+|[ivxlcdm]+)(?:\s*(?:/|of|-)\s*\d+)?\s*$", re.IGNORECASE
)
# "Page 12", "Page ii", "Sayfa 3": a label word makes a page number safe to drop in the wide band.
_PAGE_LABEL = re.compile(r"^\s*(?:page|sayfa)\s+(?:\d+|[ivxlcdm]+)\s*$", re.IGNORECASE)
# Leading section numbers: "1.", "1.1", "3.1.2", "A.1". Bookmarks usually omit them.
_ENUMERATION = re.compile(r"^\s*(?:[A-Z]\.)?\d+(?:\.\d+)*\.?\s+")
_SENTENCE_END = (".", "!", "?", ":", ";", ")", '"', "”", "»")
_HEADING_BAD_END = (".", ",", ";", ":")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    y0: float = 0.0  # top of the line's bbox, points


@dataclass
class _Block:
    page: int  # 1-based
    lines: list[_Line]
    top: float  # relative position on the page, 0..1
    bottom: float
    heading_level: int | None = None
    page_end: int | None = None
    merged_text: str | None = field(default=None, repr=False)

    @property
    def text(self) -> str:
        if self.merged_text is not None:
            return self.merged_text
        return _join_lines([line.text for line in self.lines])

    @property
    def size(self) -> float:
        return max((line.size for line in self.lines), default=0.0)

    @property
    def bold(self) -> bool:
        return all(line.bold for line in self.lines)


def parse_pdf(data: bytes) -> ParsedDocument:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")  # type: ignore[no-untyped-call]
    except Exception as exc:
        msg = "file is not a readable PDF"
        raise PermanentIngestionError(msg) from exc
    with document:
        if document.needs_pass:
            msg = "PDF is encrypted"
            raise PermanentIngestionError(msg)
        page_count = document.page_count
        blocks, size_weights, bold_chars, total_chars = _extract(document)
        toc = document.get_toc(simple=True)

    blocks = _drop_running_headers_and_page_numbers(blocks, page_count)
    blocks = _split_numbered_clauses(blocks)
    # Bookmarks define the headings only if most of them can be found in the text.
    use_toc = len(toc) >= 2 and _apply_toc(blocks, toc) >= len(toc) * _TOC_MIN_MATCH_SHARE
    if not use_toc:
        for block in blocks:  # a failed bookmark match leaves nothing behind
            block.heading_level = None
        body_size = size_weights.most_common(1)[0][0] if size_weights else 0.0
        bold_share = bold_chars / total_chars if total_chars else 0.0
        blocks = _apply_style_headings(
            blocks, body_size, use_bold=bold_share <= _BOLD_RULE_MAX_SHARE
        )
        blocks = _demote_empty_headings(blocks)
    blocks = _merge_page_continuations(blocks)

    text_blocks = tuple(
        TextBlock(text=b.text, page=b.page, heading_level=b.heading_level, page_end=b.page_end)
        for b in blocks
        if b.text
    )
    return ParsedDocument(page_count=page_count, blocks=text_blocks)


# --------------------------------------------------------------------------- extraction


def _extract(document: Any) -> tuple[list[_Block], Counter[float], int, int]:
    blocks: list[_Block] = []
    size_weights: Counter[float] = Counter()
    bold_chars = total_chars = 0
    for page in document:
        height = float(page.rect.height) or 1.0
        for raw in page.get_text("dict")["blocks"]:
            if raw.get("type", 0) != 0:  # 0 = text; images are skipped (no OCR)
                continue
            lines: list[_Line] = []
            for raw_line in raw.get("lines", []):
                raw_spans = [s for s in raw_line.get("spans", []) if not _is_footnote_ref(s)]
                spans = [s for s in raw_spans if s.get("text", "").strip()]
                if not spans:
                    continue
                text = normalize("".join(s["text"] for s in raw_spans)).strip()
                if not text:
                    continue
                weights: Counter[float] = Counter()
                line_bold = True
                for span in spans:
                    chars = len(span["text"].strip())
                    size = round(float(span["size"]), 1)
                    weights[size] += chars
                    size_weights[size] += chars
                    total_chars += chars
                    is_bold = bool(span.get("flags", 0) & _BOLD_FLAG) or bool(
                        _BOLD_FONT.search(span.get("font", ""))
                    )
                    if is_bold:
                        bold_chars += chars
                    line_bold = line_bold and is_bold
                line = _Line(
                    text=text,
                    size=weights.most_common(1)[0][0],
                    bold=line_bold,
                    y0=float(raw_line["bbox"][1]),
                )
                if lines and abs(lines[-1].y0 - line.y0) <= _SAME_ROW_TOLERANCE:
                    # PyMuPDF splits a visual row at large gaps (tab-aligned columns), e.g.
                    # "Kanun Numarası" | ": 4857". Re-join it so the row reads as one line.
                    previous = lines[-1]
                    previous.text = f"{previous.text} {line.text}"
                    previous.bold = previous.bold and line.bold
                    previous.size = max(previous.size, line.size)
                    continue
                lines.append(line)
            if lines:
                _x0, y0, _x1, y1 = raw["bbox"]
                blocks.append(
                    _Block(page=page.number + 1, lines=lines, top=y0 / height, bottom=y1 / height)
                )
    return blocks, size_weights, bold_chars, total_chars


def _is_footnote_ref(span: dict[str, Any]) -> bool:
    """A superscript number such as the "5" in "uzaktan çalışma⁵": a footnote reference, not
    text. Left in, it glues onto the heading and (being non-bold) hides it from the bold rule."""
    return bool(span.get("flags", 0) & _SUPERSCRIPT_FLAG) and span.get("text", "").strip().isdigit()


def _split_numbered_clauses(blocks: list[_Block]) -> list[_Block]:
    """A line that opens a numbered clause ("Madde 14 -", "Geçici Madde 3 -") always starts a
    new paragraph, even when the PDF put it in the middle of a text block. The chunker relies
    on clause labels at paragraph starts (structural markers)."""
    out: list[_Block] = []
    for block in blocks:
        current: list[_Line] = []
        for line in block.lines:
            if current and _NUMBERED_CLAUSE.match(line.text):
                out.append(_Block(block.page, current, block.top, block.bottom))
                current = []
            current.append(line)
        out.append(_Block(block.page, current, block.top, block.bottom))
    return out


def _join_lines(lines: list[str]) -> str:
    out = ""
    for line in lines:
        if not out:
            out = line
        elif out.endswith("-") and line[:1].islower():
            out = out[:-1] + line  # de-hyphenate a word broken across lines
        else:
            out = f"{out} {line}"
    return out.strip()


# --------------------------------------------------------------------------- cleaning


def _in_band(block: _Block, ratio: float) -> bool:
    return block.top <= ratio or block.bottom >= 1 - ratio


def _margin_key(block: _Block, ratio: float = _REPEAT_BAND) -> str | None:
    if not _in_band(block, ratio):
        return None
    return fold_case(re.sub(r"\d+", "#", block.text))


def _is_margin_noise(block: _Block, repeated: set[str]) -> bool:
    """Repetition across pages is the strong signal and works in the wide band. A lone page
    number needs the narrow band, unless it carries a label word ("Page 12")."""
    key = _margin_key(block)
    if key is None:
        return False
    if key in repeated or _PAGE_LABEL.match(block.text):
        return True
    return _in_band(block, _MARGIN_RATIO) and bool(_PAGE_NUMBER.match(block.text))


def _drop_running_headers_and_page_numbers(blocks: list[_Block], page_count: int) -> list[_Block]:
    pages_by_key: dict[str, set[int]] = {}
    for block in blocks:
        key = _margin_key(block)
        if key:
            pages_by_key.setdefault(key, set()).add(block.page)
    threshold = max(3, page_count // 2 + 1)
    repeated = {
        k for k, pages in pages_by_key.items() if page_count >= 3 and len(pages) >= threshold
    }
    return [block for block in blocks if not _is_margin_noise(block, repeated)]


# --------------------------------------------------------------------------- headings


def _match_key(text: str) -> str:
    return "".join(ch for ch in fold_case(text) if ch.isalnum())


def _heading_key(text: str) -> str:
    """Comparison key for headings and bookmark titles: without "1.1 " style enumeration,
    which some documents put in the bookmark (NIST CSWP 29) and others only in the text
    (NIST AI 100-1)."""
    return _match_key(_ENUMERATION.sub("", text, count=1))


def _apply_toc(blocks: list[_Block], toc: list[list[Any]]) -> int:
    """Mark the blocks the bookmarks point at as headings; return how many entries matched.

    Bookmarks are matched by text, not trusted blindly:

    1. on the bookmarked page or the next one (authoring tools are often off by one);
    2. then, for titles of at least two words, anywhere after the bookmarked page (some
       bookmarks point at the wrong page; NIST AI 100-1 sends appendices A-C to page 38 and
       the Executive Summary to page 1). One-word titles such as "Map" would match ordinary
       text, so they are never searched for beyond step 1.

    Leading enumeration ("1.1 ") is ignored on both sides.
    Each entry marks at most one block, and each block takes at most one entry.
    """
    entries = [
        (int(level), _heading_key(str(title)), page, len(str(title).split()))
        for level, title, page in toc
        if isinstance(page, int) and page >= 1 and _heading_key(str(title))
    ]
    keys = [_heading_key(b.text) for b in blocks]
    taken: set[int] = set()

    def mark(entry: tuple[int, str, int, int], first_page: int, last_page: int) -> bool:
        level, title_key, _, _ = entry
        for i, block in enumerate(blocks):
            if i not in taken and first_page <= block.page <= last_page and keys[i] == title_key:
                block.heading_level = min(level, _MAX_LEVEL)
                taken.add(i)
                return True
        return False

    last = max((b.page for b in blocks), default=0)
    unmatched = [e for e in entries if not mark(e, e[2], e[2] + 1)]
    matched = len(entries) - len(unmatched)
    for entry in unmatched:
        searchable = entry[3] >= _TOC_FORWARD_MIN_WORDS and len(entry[1]) >= _TOC_FORWARD_MIN_KEY
        if searchable and mark(entry, entry[2] + 2, last):
            matched += 1
    return matched


_LIST_OR_NOTE_START = re.compile(r"^(\(|\[|[-•·▪*]|[a-zçğıöşü]\)|\d+[.)]\s)")
# "Kabul Tarihi : 22/5/2003", "Kanun Numarası : 4857": a label, a spaced colon, a value; or any
# colon followed by a number.
_KEY_VALUE = re.compile(r"\S\s+:\s*\S|:\s*\d")
_SHORT_LINE_CHARS = 60


def _is_heading_line(line: _Line, body_size: float, use_bold: bool) -> bool:
    text = line.text
    if (
        len(text) > _MAX_HEADING_CHARS
        or not _LETTER.search(text)
        or text.endswith(_HEADING_BAD_END)
        or _LIST_OR_NOTE_START.match(text)  # list items and "(Ek fıkra: ...)" amendment notes
        or _KEY_VALUE.search(text)  # "Kabul Tarihi : 22/5/2003" style metadata
        or _NUMBERED_CLAUSE.match(text)  # "Madde 116 - (…" is clause text, even in bold
    ):
        return False
    larger = body_size > 0 and line.size >= body_size * _LARGER_FACTOR
    bold_at_body = use_bold and line.bold and line.size >= body_size * 0.95
    return larger or bold_at_body


def _starts_paragraph(previous: _Line | None, previous_is_heading: bool, line: _Line) -> bool:
    """A heading must begin a paragraph. That rules out bold emphasis in the middle of
    running text."""
    if previous is None or previous_is_heading:
        return True
    return (
        previous.text.endswith(_SENTENCE_END)
        or len(previous.text) < _SHORT_LINE_CHARS  # a short line ends the previous paragraph
        or (line.text.isupper() and len(line.text) > 1)
    )


def _split_style_headings(
    blocks: list[_Block], body_size: float, *, use_bold: bool
) -> list[_Block]:
    """Split blocks so that each detected heading line becomes its own one-line block."""
    out: list[_Block] = []
    for block in blocks:
        body: list[_Line] = []
        previous: _Line | None = None
        previous_is_heading = False
        for line in block.lines:
            is_heading = _is_heading_line(line, body_size, use_bold) and _starts_paragraph(
                previous, previous_is_heading, line
            )
            if is_heading:
                if body:
                    out.append(_Block(block.page, body, block.top, block.bottom))
                    body = []
                heading = _Block(block.page, [line], block.top, block.bottom)
                heading.heading_level = 0  # placeholder, real level assigned below
                out.append(heading)
            else:
                body.append(line)
            previous, previous_is_heading = line, is_heading
        if body:
            out.append(_Block(block.page, body, block.top, block.bottom))
    return out


def _apply_style_headings(
    blocks: list[_Block], body_size: float, *, use_bold: bool
) -> list[_Block]:
    blocks = _split_style_headings(blocks, body_size, use_bold=use_bold)
    headings = [b for b in blocks if b.heading_level is not None]
    larger_sizes = sorted(
        {b.size for b in headings if b.size >= body_size * _LARGER_FACTOR}, reverse=True
    )
    rank = {size: i + 1 for i, size in enumerate(larger_sizes[:_MAX_LEVEL])}
    bold_level = min(len(rank) + 1, _MAX_LEVEL)

    def base_level(block: _Block) -> int:
        return rank.get(block.size, bold_level)

    run: list[_Block] = []
    # (style base level, assigned level) of the last heading seen.
    previous: tuple[int, int] | None = None

    def close_run() -> None:
        nonlocal previous
        if not run:
            return
        bases = [base_level(b) for b in run]
        if len(run) == 1:
            # A lone heading in the same style as the previous heading is its sibling
            # ("Amaç ve kapsam" ... "Tanımlar"); any other style keeps its own level.
            same_style = previous is not None and previous[0] == bases[0]
            run[0].heading_level = previous[1] if same_style and previous else bases[0]
        elif len(set(bases)) == 1:
            # Same style, stacked with no text between: an outline ("BÖLÜM > Başlık > Madde").
            for offset, block in enumerate(run):
                block.heading_level = min(bases[0] + offset, _MAX_LEVEL)
        else:
            for block, level in zip(run, bases, strict=True):
                block.heading_level = level
        last = run[-1].heading_level
        previous = (bases[-1], last if last is not None else bases[-1])
        run.clear()

    for block in blocks:
        if block.heading_level is not None:
            run.append(block)
        else:
            close_run()
    close_run()
    return blocks


def _demote_empty_headings(blocks: list[_Block]) -> list[_Block]:
    """A heading candidate with no body text before the next heading of the same or a higher
    level heads nothing; it is front matter or layout noise, so it becomes body text.

    A chapter heading followed directly by its sub-headings is kept, because body text follows
    somewhere inside the chapter.
    """
    for i, block in enumerate(blocks):
        level = block.heading_level
        if level is None:
            continue
        has_body = False
        for later in blocks[i + 1 :]:
            if later.heading_level is None:
                has_body = True
                break
            if later.heading_level <= level:
                break
        if not has_body:
            block.heading_level = None
    return blocks


# --------------------------------------------------------------------------- page continuation


def _merge_page_continuations(blocks: list[_Block]) -> list[_Block]:
    merged: list[_Block] = []
    for block in blocks:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.heading_level is None
            and block.heading_level is None
            and block.page == (previous.page_end or previous.page) + 1
            and not previous.text.endswith(_SENTENCE_END)
            and block.text[:1].islower()
        ):
            joined = _join_lines([previous.text, block.text])
            previous.merged_text = joined
            previous.page_end = block.page
            continue
        merged.append(block)
    return merged
