"""Shared text normalisation. Pure functions, used by tokenizers, search indexing and the cache.

Two Turkish pitfalls are handled here:

* ``"İ".casefold()`` (and ``.lower()``) yields ``"i̇"``, an ``i`` followed by U+0307 COMBINING DOT
  ABOVE. Left alone, "İzin" and "izin" become different strings.
* Turkish has two i's: ``I ↔ ı`` and ``İ ↔ i``. A generic lower-casing maps ``I`` to ``i``. So
  "IŞIK" becomes "işik", which no longer matches the correctly spelled query "ışık". The
  Postgres measurement in ADR-0011 shows exactly this.

Mapping ``I → ı`` unconditionally would break English ("IT" → "ıt"). Lower-casing is therefore
language-aware: ``"tr"`` applies the Turkish mapping, ``"neutral"`` does not.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

type FoldLanguage = Literal["neutral", "tr"]

_COMBINING_DOT_ABOVE = "\u0307"
_WHITESPACE = re.compile(r"[ \t\f\v\u00a0\u2000-\u200b\u202f\u205f\u3000]+")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))
_TURKISH_UPPER = str.maketrans({"I": "ı", "İ": "i"})


def normalize(text: str) -> str:
    """NFKC (ligatures such as "ﬁ" become "fi", full-width forms become ASCII). Zero-width
    characters are removed, and horizontal whitespace runs are collapsed to one space.
    Newlines are kept."""
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    return _WHITESPACE.sub(" ", text)


def fold_case(text: str, language: FoldLanguage = "neutral") -> str:
    """Case-fold for matching (never for display).

    * neutral: "İSTANBUL" → "istanbul", "IŞIK" → "işik", "Straße" → "strasse"
    * tr:      "İSTANBUL" → "istanbul", "IŞIK" → "ışık"
    """
    text = normalize(text)
    text = text.translate(_TURKISH_UPPER) if language == "tr" else text.replace("İ", "i")
    folded = text.casefold()
    # A decomposed "İ" (I + U+0307) can arrive from some PDFs. After folding it is i + U+0307.
    return folded.replace("i" + _COMBINING_DOT_ABOVE, "i")


def fold_language_for(ts_config: str) -> FoldLanguage:
    """The fold mode that matches a collection's Postgres text-search configuration."""
    return "tr" if ts_config == "turkish" else "neutral"


def normalize_filename(name: str) -> str:
    """Normalise an uploaded file name.

    The result is NFC, so macOS (which sends NFD) and Windows produce the same string. Any
    client-side directory part is stripped, and so are control characters. The length is capped
    at 255 characters.
    """
    name = unicodedata.normalize("NFC", name)
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C").strip()
    return name[:255]
