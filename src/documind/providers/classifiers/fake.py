"""Deterministic fake injection classifier for tests: a fixed score per marker word."""

from __future__ import annotations

from collections.abc import Mapping


class FakeInjectionClassifier:
    def __init__(self, scores: Mapping[str, float] | None = None, *, default: float = 0.0) -> None:
        self._scores = dict(scores or {})
        self._default = default
        self.calls: list[str] = []

    @property
    def model_name(self) -> str:
        return "fake-injection-classifier"

    async def injection_probability(self, text: str) -> float:
        self.calls.append(text)
        lowered = text.lower()
        return max(
            (score for marker, score in self._scores.items() if marker in lowered),
            default=self._default,
        )
