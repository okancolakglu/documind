"""Text helpers shared by the deterministic fake providers."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens; Unicode-aware so Turkish letters stay intact."""
    return [token.casefold() for token in _WORD_RE.findall(text)]
