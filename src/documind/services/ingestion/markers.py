"""Structural markers: article-like labels that become the last level of ``section_path``.

Statutes are organised by numbered articles ("Madde 17", "GEÇİCİ MADDE 1", "Article 5"), and
these numbers are what users cite and search for. They usually start a body paragraph rather
than being a heading line, so the parser cannot see them; the chunker can.

Patterns are matched against **case-folded** text (``fold_case`` with the collection's
language), never with ``re.IGNORECASE``. Python's ``re`` treats i, ı, I and İ as one letter
under IGNORECASE (measured: ``re.match("ilik", "ILIK", re.I)`` matches), which conflates two
different Turkish letters, and it is a different rule from the one lexical search uses
(ADR-0011). Folding gives one rule for both. Patterns must therefore be written in lower
case. Each pattern is applied to the first ``MATCH_WINDOW`` characters of a paragraph
only, which bounds the cost of a badly written (user-supplied) pattern.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from documind.core.errors import InvalidInputError
from documind.domain.text import FoldLanguage, fold_case, normalize

DEFAULT_STRUCTURAL_MARKERS: tuple[str, ...] = (
    r"^madde\s+\d+",
    r"^(ek|geçici)\s+madde\s+\d+",
    r"^article\s+\d+",
)
MAX_MARKERS = 10
MAX_PATTERN_CHARS = 200
MATCH_WINDOW = 80
# An upper-case letter that is not part of an escape such as \S, \W, \D or \B.
_UPPER_OUTSIDE_ESCAPE = re.compile(r"(?<!\\)[A-ZÇĞİÖŞÜ]")
_TRAILING_PUNCTUATION = re.compile(r"[^\w]+$")


def validate_marker_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
    """Return the patterns unchanged if they are usable, else raise InvalidInputError."""
    if len(patterns) > MAX_MARKERS:
        msg = f"at most {MAX_MARKERS} structural markers are allowed"
        raise InvalidInputError(msg)
    for pattern in patterns:
        if not pattern or len(pattern) > MAX_PATTERN_CHARS:
            msg = f"structural marker patterns must be 1-{MAX_PATTERN_CHARS} characters"
            raise InvalidInputError(msg)
        if _UPPER_OUTSIDE_ESCAPE.search(pattern):
            msg = (
                f"structural marker {pattern!r} contains upper-case letters; patterns are "
                "matched against case-folded text, so write them in lower case"
            )
            raise InvalidInputError(msg)
        try:
            re.compile(pattern)
        except re.error as exc:
            msg = f"structural marker {pattern!r} is not a valid regular expression: {exc}"
            raise InvalidInputError(msg) from exc
    return tuple(patterns)


def compile_markers(patterns: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in validate_marker_patterns(patterns))


def marker_label(
    text: str, markers: Sequence[re.Pattern[str]], language: FoldLanguage = "neutral"
) -> str | None:
    """The marker at the start of ``text`` in its original spelling, e.g. "GEÇİCİ MADDE 1".

    The match runs on folded text; the label takes the same number of words from the
    original text, so the section path keeps the document's own capitalisation.
    """
    if not markers:
        return None
    window = normalize(text)[:MATCH_WINDOW]
    folded = fold_case(window, language)
    for pattern in markers:
        match = pattern.match(folded)
        if match is None or not match.group(0).strip():
            continue
        if len(folded) == len(window):  # folding kept positions: cut the original there
            label = window[: match.end()]
        else:  # e.g. "ß" -> "ss": fall back to the same number of words
            label = " ".join(window.split()[: len(match.group(0).split())])
        return _TRAILING_PUNCTUATION.sub("", label.strip()) or None
    return None
