"""Query language detection for the cache scope (ADR-0006).

bge-m3 is multilingual: a Turkish question and its English translation embed close together, so
without a language field an English question could be served a cached Turkish answer. The
language is part of the L1 key and an L2 tag.

A small heuristic is used, not a detection library:

* Only two languages matter (the corpus and the prompt rules are Turkish and English), and the
  question is short. General detectors (langdetect, fastText LID, lingua) are tuned for longer
  text and many languages. langdetect is also non-deterministic unless seeded, and lingua and
  fastText ship 100+ MB of models.
* A cache key must be deterministic and cheap. This is a pure function with no dependency, so
  it lives in the domain layer next to the number parser.

Accuracy is measured on the qa_v1 questions and the cache pairs (``tests/unit/test_language.py``,
``evals.tools.calibrate_cache``). A question with no signal at all ("GDPR Article 83") is
``"und"``. It then shares cache entries only with other undetermined questions.
"""

from __future__ import annotations

import re
from typing import Literal

from documind.domain.text import fold_case

type QueryLanguage = Literal["tr", "en", "und"]

_TURKISH_LETTERS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_WORD = re.compile(r"[^\W\d_]+")
# Function and question words. Short and frequent on purpose: a question nearly always has one.
_TURKISH_WORDS = frozenset(
    {
        "ve", "bir", "bu", "şu", "ile", "için", "göre", "olarak", "veya", "ya", "da", "de",
        "en", "az", "çok", "kaç", "ne", "nedir", "neler", "nelerdir", "nasıl", "hangi",
        "hangisi", "kim", "kimdir", "neden", "niçin", "mı", "mi", "mu", "mü", "midir", "mıdır",
        "mudur", "müdür", "var", "yok", "olan", "olur", "eder", "gün", "yıl", "ay", "hafta",
        "süre", "süresi", "madde", "maddesi", "işçi", "işveren", "izin", "kadar", "sonra",
        "önce", "zaman", "hakkı", "ücret", "nerede", "gibi", "ise", "değil",
    }
)  # fmt: skip
_ENGLISH_WORDS = frozenset(
    {
        "the", "a", "an", "of", "is", "are", "was", "were", "what", "which", "who", "how",
        "when", "where", "why", "many", "much", "does", "do", "did", "can", "must", "should",
        "in", "on", "to", "for", "by", "with", "under", "according", "and", "or", "not", "be",
        "it", "its", "this", "that", "there", "any", "maximum", "minimum", "days", "weeks",
        "article", "employer", "employee", "leave", "please", "you", "your", "my", "me", "we",
        "our", "all", "before", "after", "from", "at", "as", "if", "new", "will", "has", "have",
        "been", "than", "about", "into", "instructions",
    }
)  # fmt: skip
_TURKISH_SUFFIX = re.compile(r"(?:lar|ler|ları|leri|dır|dir|dur|dür|sı|si|su|sü)$")


def detect_language(text: str) -> QueryLanguage:
    """``"tr"``, ``"en"`` or ``"und"`` (undetermined) for a short question."""
    words = [fold_case(w, "neutral") for w in _WORD.findall(text)]
    turkish = 2 * len(_TURKISH_LETTERS.findall(text))
    turkish += sum(w in _TURKISH_WORDS for w in words)
    turkish += sum(1 for w in words if len(w) > 4 and _TURKISH_SUFFIX.search(w))
    english = sum(w in _ENGLISH_WORDS for w in words)
    if turkish > english:
        return "tr"
    if english > turkish:
        return "en"
    return "und"
