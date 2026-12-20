"""Cache-key helpers for questions (ADR-0006). Pure functions.

The L1 key hashes ``cache_normalize(question)``. The L2 semantic cache additionally requires
equal ``query_signature``s: two questions about different numbers or dates are different
questions, however close their embeddings are ("Madde 17" and "Madde 18" embed almost
identically).
"""

from __future__ import annotations

import re

from documind.domain.language import QueryLanguage
from documind.domain.text import FoldLanguage, fold_case, format_number, normalize, parse_numbers

_TRAILING_PUNCTUATION = re.compile(r"[\s?!.,;:…]+$")
_MONTHS = {
    # Turkish stems match inflected forms too ("Ocak'ta", "ocakta", "mayısta").
    "ocak": 1, "şubat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "haziran": 6,
    "temmuz": 7, "ağustos": 8, "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}  # fmt: skip
_ENGLISH_MONTHS = frozenset(list(_MONTHS)[12:])
_LETTERS = re.compile(r"[^\W\d_]+")


def cache_normalize(text: str, language: QueryLanguage) -> str:
    """The exact-cache form of a question: NFKC, case folding in the question's language
    (Turkish I/ı rules only for Turkish), whitespace collapsed (newlines included), trailing
    punctuation removed."""
    fold: FoldLanguage = "tr" if language == "tr" else "neutral"
    folded = " ".join(fold_case(text, fold).split())
    return _TRAILING_PUNCTUATION.sub("", folded)


def _month_of(raw: str) -> int | None:
    english = fold_case(raw, "neutral")
    if english in _ENGLISH_MONTHS:  # English months only as whole words; "may" is a verb too
        return None if english == "may" else _MONTHS[english]
    turkish = fold_case(raw, "tr")
    for stem, month in list(_MONTHS.items())[:12]:
        # Inflected forms: "ocakta", "Ocak'ta" (two words here), "mayısın". Not "aralığı":
        # "aralık" also means "interval", and its inflections soften the k.
        if turkish.startswith(stem) and len(turkish) - len(stem) <= 4:
            return month
    return None


def query_signature(text: str, language: QueryLanguage) -> frozenset[str]:
    """The numbers and month names of a question, as comparable strings.

    Numbers use the strict parser (a lone "bir" / "one" is not a number), so "Bir işçi kaç gün
    izin alır?" and "İşçi kaç gün izin alır?" have the same, empty signature. Months are
    language-independent: "Ocak" and "January" are both ``m1``. English "may" is ignored.
    """
    numbers = {
        f"n{format_number(v)}" for v in parse_numbers(text, lenient=False, turkish=language == "tr")
    }
    months: set[str] = set()
    for raw in _LETTERS.findall(normalize(text)):
        month = _month_of(raw)
        if month is not None:
            months.add(f"m{month}")
    return frozenset(numbers | months)


# --------------------------------------------------------------------------- negation, direction
#
# Optional L2 signatures, off by default (CACHE_NEGATION_SIGNATURE, CACHE_DIRECTION_SIGNATURE).
# Measured on cache_pairs_v1: Turkish negation is a verb suffix ("işlenebilir" / "işlenemez",
# cosine 0.99 with bge-m3), and "en az" / "en çok" pairs reach 0.97. No similarity threshold
# separates them from paraphrases (ADR-0006, Calibration). Turkish negation: -mA- ("yapılmaz",
# "feshedilemez", "çalıştırılmamaları", "yapılmıyor") or "değil"; English: separate words.
_TR_NEGATION = re.compile(
    r"(?:[ae]m[ae]z|m[ae]z|m[ae]m[ae]|m[ıiuü]yor|m[ae]d[ae]n|m[ae]s[ıi]n)(?:[a-zçğıöşü]*)$"
)
_TR_NEGATION_WORDS = frozenset({"değil", "değildir", "yok", "hiç"})
_EN_NEGATION_WORDS = frozenset({"not", "no", "never", "without", "cannot", "nor"})
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


def negation_signature(text: str) -> int:
    """The number of negation markers. A count, not a flag:
    "açık rıza olmadan işlenebilir mi" and "... olmadan işlenemez mi" both contain one marker
    ("olmadan"); only the count tells them apart."""
    count = 0
    for raw in _WORD.findall(text):
        word = fold_case(raw, "tr")
        english = fold_case(raw) in _EN_NEGATION_WORDS or raw.lower().endswith("n't")
        # Stems of five letters or fewer are skipped: "kaz", "yaz" are not negations.
        turkish = word in _TR_NEGATION_WORDS or (len(word) > 5 and _TR_NEGATION.search(word))
        if english or turkish:
            count += 1
    return count


# Direction classes: synonyms share a class ("en fazla" = "en çok" = "maximum").
_DIRECTIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "max",
        re.compile(
            r"\b(?:en (?:çok|fazla|yüksek|geç|uzun)|üst sınır\w*|azami|maximum|highest|"
            r"at most|latest|longest)\b"
        ),
    ),
    (
        "min",
        re.compile(
            r"\b(?:en (?:az|düşük|erken|kısa)|alt sınır\w*|asgari|minimum|lowest|at least|"
            r"earliest|shortest)\b"
        ),
    ),
    ("before", re.compile(r"\b(?:\w*(?:dan|den|tan|ten) önce|before|prior to)\b")),
    ("after", re.compile(r"\b(?:\w*(?:dan|den|tan|ten) sonra|after|following)\b")),
)


def direction_signature(text: str) -> frozenset[str]:
    """Direction words of a question as classes ("max", "min", "before", "after")."""
    folded = fold_case(text, "tr")
    return frozenset(name for name, pattern in _DIRECTIONS if pattern.search(folded))


def cache_signature(
    text: str, language: QueryLanguage, *, negation: bool = False, direction: bool = False
) -> frozenset[str]:
    """The L2 signature: numbers and dates always; negation count and direction classes when
    their flags are on. Two questions can share an L2 entry only if their signatures are
    equal."""
    tokens = set(query_signature(text, language))
    if negation:
        tokens.add(f"neg{negation_signature(text)}")
    if direction:
        tokens.update(f"dir:{name}" for name in direction_signature(text))
    return frozenset(tokens)
