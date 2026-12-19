"""Text helpers shared by the deterministic fake providers."""

from __future__ import annotations

import re

from documind.domain.text import fold_case

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Case-folded word tokens (Turkish-safe: no stray combining dots)."""
    return _WORD_RE.findall(fold_case(text))
