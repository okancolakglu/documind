"""Markdown parser: ATX (``#``) and setext (``===`` / ``---``) headings, paragraphs split by
blank lines. Fenced code blocks are kept verbatim, and a ``#`` inside them is not a heading.
Markdown has no pages, so every block is on page 1."""

from __future__ import annotations

import re

from documind.domain.entities import ParsedDocument, TextBlock
from documind.domain.text import normalize

_ATX = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^(```|~~~)")
_SETEXT = re.compile(r"^(=+|-+)[ \t]*$")


def parse_markdown(text: str) -> ParsedDocument:
    blocks: list[TextBlock] = []
    paragraph: list[str] = []
    in_fence = False

    def flush() -> None:
        if paragraph:
            content = "\n".join(paragraph).strip()
            if content:
                blocks.append(TextBlock(text=content, page=1))
            paragraph.clear()

    for raw_line in normalize(text.replace("\r\n", "\n").replace("\r", "\n")).split("\n"):
        line = raw_line.rstrip()
        if _FENCE.match(line.lstrip()):
            in_fence = not in_fence
            paragraph.append(line)
            continue
        if in_fence:
            paragraph.append(line)
            continue
        atx = _ATX.match(line)
        if atx:
            flush()
            level = len(atx.group(1))
            blocks.append(TextBlock(text=atx.group(2).strip(), page=1, heading_level=level))
            continue
        setext = _SETEXT.match(line)
        if setext and len(paragraph) == 1 and paragraph[0].strip():
            level = 1 if setext.group(1).startswith("=") else 2
            title = paragraph.pop().strip()
            blocks.append(TextBlock(text=title, page=1, heading_level=level))
            continue
        if not line.strip():
            flush()
            continue
        paragraph.append(line)
    flush()
    return ParsedDocument(page_count=1, blocks=tuple(blocks))
