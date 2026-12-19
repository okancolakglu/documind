"""Token counters (ADR-0003).

The default ``tiktoken:cl100k_base`` is an *approximation*: bge-m3 uses an XLM-RoBERTa
SentencePiece tokenizer, which splits Turkish words into more pieces than cl100k_base does.
Chunk sizes are therefore targets, not hard model limits. bge-m3 accepts up to 8192 tokens, far
above the ~450-token target, so the approximation is safe.
"""

from __future__ import annotations

from functools import lru_cache

import tiktoken


class TiktokenCounter:
    def __init__(self, encoding: str = "cl100k_base") -> None:
        self._encoding = tiktoken.get_encoding(encoding)
        self._name = f"tiktoken:{encoding}"

    @property
    def name(self) -> str:
        return self._name

    def count(self, text: str) -> int:
        # disallowed_special=() treats text such as "<|endoftext|>" in a document as plain text.
        return len(self._encoding.encode(text, disallowed_special=()))


class WhitespaceCounter:
    """Deterministic, dependency-free counter for tests: one token per whitespace-separated word."""

    @property
    def name(self) -> str:
        return "whitespace"

    def count(self, text: str) -> int:
        return len(text.split())


@lru_cache(maxsize=8)
def tiktoken_counter(encoding: str) -> TiktokenCounter:
    return TiktokenCounter(encoding)
