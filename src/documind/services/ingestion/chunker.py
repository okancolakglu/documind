"""Structure-aware recursive chunker (ADR-0003). A pure function of its inputs.

Algorithm:

1. Walk the blocks and keep a heading stack. Every body block belongs to the section named by
   the current stack, so ``section_path`` is "H1 > H2 > H3". A paragraph that starts with a
   structural marker ("Madde 7", see ``markers.py``) opens a sub-section: the marker becomes the
   last level ("H1 > H2 > H3 > Madde 7") and stays there for the following paragraphs, and so
   for every chunk of a long article, until the next marker or heading.
2. Inside a section, paragraphs are packed greedily up to ``target_tokens``. A paragraph that
   does not fit is split into sentences, and a sentence longer than the target is hard-split on
   word boundaries.
3. Consecutive chunks of the same section overlap by whole sentences, about
   ``overlap_ratio * target_tokens`` tokens. Overlap never crosses a section boundary.
4. ``page_start`` / ``page_end`` are the minimum / maximum pages of the text in the chunk. A
   paragraph that the parser merged across a page break carries both pages.

Token counts come from an injected ``count_tokens``. With the default tiktoken counter they
approximate the embedding model's tokenizer, so sizes are targets, not hard limits.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from documind.domain.entities import ChunkDraft, ParsedDocument
from documind.domain.text import FoldLanguage
from documind.services.ingestion.markers import marker_label

PATH_SEPARATOR = " > "
# Break after . ! ? … when followed by whitespace and an upper-case letter, a digit or an
# opening quote/bracket. A few common abbreviations are protected.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+(?=[\"“'(\[]?[A-ZÇĞİÖŞÜ0-9])")
_ABBREVIATIONS = ("vb.", "vs.", "md.", "No.", "Dr.", "Prof.", "bkz.", "e.g.", "i.e.", "etc.")
# Start a new chunk at a paragraph boundary once the current chunk is at least this full.
_MIN_FILL_TO_BREAK = 0.5


@dataclass(frozen=True, slots=True)
class ChunkingRules:
    """Per-collection chunking settings (ADR-0003)."""

    structural_markers: tuple[re.Pattern[str], ...] = ()
    fold_language: FoldLanguage = "neutral"


@dataclass(frozen=True, slots=True)
class _Unit:
    """A sentence (or sentence fragment) with its page range and paragraph id."""

    text: str
    tokens: int
    page_start: int
    page_end: int
    paragraph: int


def split_sentences(text: str) -> list[str]:
    pieces: list[str] = []
    buffer = ""
    for piece in _SENTENCE_BREAK.split(text):
        buffer = f"{buffer} {piece}".strip() if buffer else piece
        if not buffer.endswith(_ABBREVIATIONS):
            pieces.append(buffer)
            buffer = ""
    if buffer:
        pieces.append(buffer)
    return [p for p in (p.strip() for p in pieces) if p]


def _hard_split(text: str, count_tokens: Callable[[str], int], limit: int) -> list[str]:
    """Split on word boundaries into pieces of at most ``limit`` tokens."""
    pieces: list[str] = []
    current: list[str] = []
    tokens = 0
    for word in text.split():
        word_tokens = count_tokens(word)
        if current and tokens + word_tokens > limit:
            pieces.append(" ".join(current))
            current, tokens = [], 0
        current.append(word)
        tokens += word_tokens
    if current:
        pieces.append(" ".join(current))
    return pieces


def _sections(
    document: ParsedDocument, rules: ChunkingRules
) -> list[tuple[str | None, list[tuple[str, int, int]]]]:
    """Group body paragraphs by heading path: [(section_path, [(text, page, last_page)])]."""
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str | None, list[tuple[str, int, int]]]] = []
    heading_path: str | None = None
    marker: str | None = None
    current: list[tuple[str, int, int]] = []

    def path() -> str | None:
        if marker is None:
            return heading_path
        return f"{heading_path}{PATH_SEPARATOR}{marker}" if heading_path else marker

    def flush() -> None:
        nonlocal current
        if current:
            sections.append((path(), current))
            current = []

    for block in document.blocks:
        if block.heading_level is not None:
            flush()
            stack = [(lvl, title) for lvl, title in stack if lvl < block.heading_level]
            stack.append((block.heading_level, block.text.strip()))
            heading_path = PATH_SEPARATOR.join(title for _, title in stack) or None
            marker = None
            continue
        text = block.text.strip()
        if not text:
            continue
        label = marker_label(text, rules.structural_markers, rules.fold_language)
        if label is not None and label != marker:
            flush()
            marker = label
        current.append((text, block.page, block.last_page))
    flush()
    return sections


def _units(
    paragraphs: Iterable[tuple[str, int, int]], count_tokens: Callable[[str], int], target: int
) -> list[_Unit]:
    units: list[_Unit] = []
    for paragraph_id, (text, page_start, page_end) in enumerate(paragraphs):
        tokens = count_tokens(text)
        pieces = [text] if tokens <= target else split_sentences(text)
        for piece in pieces:
            piece_tokens = tokens if len(pieces) == 1 else count_tokens(piece)
            parts = [piece] if piece_tokens <= target else _hard_split(piece, count_tokens, target)
            for part in parts:
                part_tokens = piece_tokens if len(parts) == 1 else count_tokens(part)
                units.append(_Unit(part, part_tokens, page_start, page_end, paragraph_id))
    return units


def _join(units: list[_Unit]) -> str:
    out = ""
    for i, unit in enumerate(units):
        if i == 0:
            out = unit.text
        else:
            separator = "\n\n" if unit.paragraph != units[i - 1].paragraph else " "
            out = f"{out}{separator}{unit.text}"
    return out


def _overlap_tail(units: list[_Unit], budget: int) -> list[_Unit]:
    tail: list[_Unit] = []
    used = 0
    for unit in reversed(units):
        if used + unit.tokens > budget:
            break
        tail.insert(0, unit)
        used += unit.tokens
    # Overlap must never cover the whole previous chunk, or no progress would be made.
    return tail if len(tail) < len(units) else tail[1:]


def _pack_section(
    units: list[_Unit], *, target_tokens: int, overlap_budget: int
) -> list[list[_Unit]]:
    """Greedy packing of one section's units into chunks (lists of units), with overlap."""
    chunks: list[list[_Unit]] = []
    current: list[_Unit] = []
    fresh = 0  # units in `current` that are not overlap carried over from the previous chunk
    tokens = 0

    def emit() -> None:
        nonlocal current, fresh, tokens
        if fresh:
            chunks.append(current)
            current = _overlap_tail(current, overlap_budget)
            fresh = 0
            tokens = sum(u.tokens for u in current)

    for i, unit in enumerate(units):
        starts_paragraph = i > 0 and unit.paragraph != units[i - 1].paragraph
        paragraph_tokens = sum(u.tokens for u in units[i:] if u.paragraph == unit.paragraph)
        if (
            starts_paragraph
            and fresh
            and tokens + paragraph_tokens > target_tokens
            and tokens >= target_tokens * _MIN_FILL_TO_BREAK
        ):
            emit()  # prefer to break at a paragraph boundary
        elif fresh and tokens + unit.tokens > target_tokens:
            emit()
        current.append(unit)
        fresh += 1
        tokens += unit.tokens
    emit()
    return chunks


def chunk_document(
    document: ParsedDocument,
    *,
    count_tokens: Callable[[str], int],
    target_tokens: int,
    overlap_ratio: float,
    rules: ChunkingRules | None = None,
) -> list[ChunkDraft]:
    if target_tokens < 1:
        msg = "target_tokens must be positive"
        raise ValueError(msg)
    overlap_budget = int(target_tokens * overlap_ratio)
    drafts: list[ChunkDraft] = []
    for section_path, paragraphs in _sections(document, rules or ChunkingRules()):
        units = _units(paragraphs, count_tokens, target_tokens)
        for chunk_units in _pack_section(
            units, target_tokens=target_tokens, overlap_budget=overlap_budget
        ):
            content = _join(chunk_units)
            drafts.append(
                ChunkDraft(
                    index=len(drafts),
                    content=content,
                    section_path=section_path,
                    page_start=min(u.page_start for u in chunk_units),
                    page_end=max(u.page_end for u in chunk_units),
                    token_count=count_tokens(content),
                )
            )
    return drafts
