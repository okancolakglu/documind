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
from collections.abc import Mapping, Sequence
from decimal import Decimal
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


def match_key(text: str) -> str:
    """Comparison form for fuzzy text matching: NFKC, Turkish case folding, collapsed
    whitespace (newlines included).

    Turkish folding is applied whatever the language. Matching always folds both sides the same
    way, so English "I" -> "ı" is harmless there, and Turkish "İ"/"I" fold correctly. The eval
    relevance rule (ADR-0013) and the citation verifier (ADR-0005) share this function, so a
    quote is judged by the same rule as gold evidence.
    """
    return " ".join(fold_case(text, "tr").split())


def strip_punctuation(text: str) -> str:
    """Replace every Unicode punctuation character with a space and collapse whitespace.

    Models re-punctuate quotes (straight vs curly quotes, dashes, a dropped comma), and PDF
    text carries hyphenation. None of that changes what was quoted.
    """
    cleaned = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(cleaned.split())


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


# --------------------------------------------------------------------------- numbers
#
# Numbers in Turkish and English text, as values: "270", "ikiyüzyetmiş", "iki yüz yetmiş" and
# "two hundred seventy" are all Decimal(270). Used by the output guard's numeric consistency
# check (ADR-0005): every number in an answer must occur in a cited source, as digits or as
# words.
#
# The parser is asymmetric on purpose. A false refusal costs more than a missed check
# (ADR-0005), so:
#
# * strict (the answer): only unambiguous number words count. A lone "bir" / "one" is an
#   article far more often than a number, and Turkish words are read only in Turkish text
#   (in English, "on" is a preposition, not ten). A number word must be complete, or carry an
#   ordinal suffix ("üçüncü"). A number the parser misses in the answer is simply not checked.
# * lenient (the sources): suffixed words count too ("ellisine" = 50, "altmış gün"), and so
#   does every part of a compound number ("yüz yirmi" = 120, and also 100 and 20). An extra
#   value on the source side can only make the check more permissive.

_TR_UNITS = {
    "sıfır": 0, "bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5,
    "altı": 6, "yedi": 7, "sekiz": 8, "dokuz": 9,
}  # fmt: skip
_TR_TENS = {
    "on": 10, "yirmi": 20, "otuz": 30, "kırk": 40, "elli": 50,
    "altmış": 60, "yetmiş": 70, "seksen": 80, "doksan": 90,
}  # fmt: skip
_TR_SCALES = {"bin": 1_000, "milyon": 1_000_000, "milyar": 1_000_000_000}
_TR_HUNDRED = "yüz"
_TR_HALF = "buçuk"
_TR_MORPHEMES = sorted(
    [*_TR_UNITS, *_TR_TENS, *_TR_SCALES, _TR_HUNDRED, _TR_HALF], key=len, reverse=True
)
_TR_ORDINAL = re.compile(r"(?:ı|i|u|ü)?(?:nc|nç)(?:ı|i|u|ü)$")
# "yüzde" is the percent marker ("yüzde elli" = %50), never "hundred + locative".
_TR_PERCENT = "yüzde"

_EN_SMALL = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
_EN_SCALES = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}
_EN_HUNDRED = "hundred"
# Tokens that are numbers only inside a longer number: "one" ("one of the"), "a" ("a hundred")
# and the Turkish "bir" ("bir yılda" = "in a year").
_STANDALONE_AMBIGUOUS = frozenset({"one", "bir"})

_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*|\d+(?:[.,]\d+)*|%")
_CITATION_MARK = re.compile(r"\[\s*S\d+\s*\]|\bS[1-9]\b")
_TURKISH_HINT = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TURKISH_WORDS = frozenset({"ve", "bir", "bu", "ile", "için", "göre", "olarak", "veya", "en", "az"})


def _segment_turkish(word: str) -> tuple[list[str], str] | None:
    """Split a folded word into number morphemes, greedily from the left.

    Returns the morphemes and the unparsed rest, or ``None`` if the word does not start with
    one. "ikiyüzyetmiş" -> (["iki", "yüz", "yetmiş"], ""); "ellisine" -> (["elli"], "sine").
    """
    parts: list[str] = []
    rest = word
    while rest:
        found = next((m for m in _TR_MORPHEMES if rest.startswith(m)), None)
        if found is None:
            break
        parts.append(found)
        rest = rest[len(found) :]
    return (parts, rest) if parts else None


def _compose(values: Sequence[int | str], hundred: str, scales: Mapping[str, int]) -> Decimal:
    """Combine number parts in descending order: [2, "yüz", 70] -> 270."""
    total, current, half = 0, 0, False
    for v in values:
        if v == hundred:
            current = (current or 1) * 100
        elif isinstance(v, str) and v in scales:
            total += (current or 1) * scales[v]
            current = 0
        elif v == _TR_HALF:
            half = True
        elif isinstance(v, int):
            current += v
    value = Decimal(total + current)
    return value + Decimal("0.5") if half else value


def _turkish_parts(morphemes: Sequence[str]) -> list[int | str]:
    parts: list[int | str] = []
    for m in morphemes:
        if m in _TR_UNITS:
            parts.append(_TR_UNITS[m])
        elif m in _TR_TENS:
            parts.append(_TR_TENS[m])
        else:
            parts.append(m)  # yüz, bin, milyon, milyar, buçuk
    return parts


def _digits(token: str) -> list[Decimal]:
    """Digit tokens. Turkish "1.000" and English "1,000" are thousands, "7,5" and "7.5" are
    decimals, and a dotted sequence such as "1.2.3" yields its parts."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token) or re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
        return [Decimal(re.sub(r"\D", "", token))]
    if re.fullmatch(r"\d+[.,]\d+", token):
        return [Decimal(token.replace(",", "."))]
    return [Decimal(part) for part in re.split(r"[.,]", token)]


def looks_turkish(text: str) -> bool:
    """Heuristic for the strict parser: Turkish letters, or at least two Turkish function
    words."""
    if _TURKISH_HINT.search(text):
        return True
    words = fold_case(text, "tr").split()
    return sum(w in _TURKISH_WORDS for w in words) >= 2


def parse_numbers(text: str, *, lenient: bool, turkish: bool | None = None) -> frozenset[Decimal]:
    """Every number in ``text`` as a ``Decimal``, digits and Turkish or English words.

    ``lenient=False`` is for answers and ``lenient=True`` for sources; see the module note above.
    Citation markers such as "[S1]" are not numbers. ``turkish`` overrides the strict parser's
    own language guess (``looks_turkish``) when the caller knows the language.
    """
    # Tokens come from the unfolded text; each language folds its own way, so English "SIX"
    # stays "six" (Turkish folding would give "sıx") and Turkish "ALTI" becomes "altı".
    tokens = _WORD.findall(normalize(_CITATION_MARK.sub(" ", text)))
    read_turkish = lenient or (looks_turkish(text) if turkish is None else turkish)
    found: set[Decimal] = set()
    run: list[int | str] = []
    run_lang = ""
    run_words: list[str] = []

    def flush() -> None:
        nonlocal run, run_lang, run_words
        if run:
            hundred = _TR_HUNDRED if run_lang == "tr" else _EN_HUNDRED
            scales = _TR_SCALES if run_lang == "tr" else _EN_SCALES
            alone = len(run_words) == 1 and run_words[0] in _STANDALONE_AMBIGUOUS
            if lenient or not alone:
                found.add(_compose(run, hundred, scales))
            if lenient:
                found.update(Decimal(v) for v in run if isinstance(v, int))
                found.update(Decimal(_TR_SCALES.get(str(v), 0)) for v in run if v in _TR_SCALES)
        run, run_lang, run_words = [], "", []

    for raw in tokens:
        if raw[0].isdigit():
            flush()
            found.update(_digits(raw))
            continue
        token, en_token = fold_case(raw, "tr"), fold_case(raw, "neutral")
        if token == _TR_PERCENT or en_token in {"%", "percent"}:
            flush()
            continue
        if en_token in {"and", "a"}:
            # "two hundred and seventy" / "a hundred": connectors inside an English number.
            if run_lang != "en":
                flush()
            continue
        english = [_EN_SMALL.get(p, p) for p in en_token.split("-")]
        if all(isinstance(p, int) or p in _EN_SCALES or p == _EN_HUNDRED for p in english):
            if run_lang not in ("", "en"):
                flush()
            run_lang = "en"
            run.extend(english)
            run_words.append(en_token)
            continue
        segmented = _segment_turkish(token) if read_turkish else None
        if segmented is not None:
            morphemes, rest = segmented
            complete = rest == "" or bool(_TR_ORDINAL.fullmatch(rest))
            if complete or lenient:
                if run_lang not in ("", "tr"):
                    flush()
                run_lang = "tr"
                run.extend(_turkish_parts(morphemes))
                run_words.append(token)
                if not complete:  # a suffix ends the number: "ellisine sahip"
                    flush()
                continue
        flush()
    flush()
    return frozenset(found)


def format_number(value: Decimal) -> str:
    """Display form: 270, 7.5."""
    normal = value.normalize()
    return f"{normal:f}" if normal != normal.to_integral_value() else str(int(normal))
