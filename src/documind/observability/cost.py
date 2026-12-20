"""Per-query LLM cost from a committed price table (ADR-0008).

``config/llm_prices.yaml`` maps ``<provider>/<model>`` to USD per 1M input and output tokens.

* Local providers (Ollama, fake) cost ``0``.
* A model that is not in the table costs ``None`` ("unknown"), never ``0``: a silent zero would
  make a paid model look free in /v1/metrics. One warning is logged per unknown model.

Cache hits make no LLM call and cost ``0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from documind.core.logging import get_logger
from documind.domain.entities import TokenUsage

logger = get_logger(__name__)

MILLION = Decimal(1_000_000)
COST_QUANTUM = Decimal("0.000001")  # query_logs.est_cost_usd is NUMERIC(10, 6)


@dataclass(frozen=True, slots=True)
class Price:
    input_per_million: Decimal
    output_per_million: Decimal


@dataclass(slots=True)
class PriceTable:
    prices: dict[str, Price]
    local_providers: frozenset[str]
    _warned: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, path: Path) -> PriceTable:
        data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.from_mapping(data)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> PriceTable:
        prices = {
            str(name): Price(Decimal(str(p["input"])), Decimal(str(p["output"])))
            for name, p in (data.get("models") or {}).items()
        }
        return cls(prices, frozenset(str(p) for p in data.get("local_providers") or ()))

    def estimate(
        self, provider: str, model: str | None, usage: TokenUsage | None
    ) -> Decimal | None:
        """USD for one query, or ``None`` when the price is unknown."""
        if usage is None or model is None:
            return Decimal(0)  # no LLM call
        if provider in self.local_providers:
            return Decimal(0)
        price = self.prices.get(f"{provider}/{model}")
        if price is None:
            key = f"{provider}/{model}"
            if key not in self._warned:
                self._warned.add(key)
                logger.warning("llm_price_unknown", model=key, cost="null")
            return None
        cost = (
            Decimal(usage.prompt_tokens) * price.input_per_million
            + Decimal(usage.completion_tokens) * price.output_per_million
        ) / MILLION
        return cost.quantize(COST_QUANTUM)


@dataclass(frozen=True, slots=True)
class CostEstimator:
    """A price table bound to the configured LLM provider."""

    table: PriceTable
    provider: str

    def __call__(self, model: str | None, usage: TokenUsage | None) -> Decimal | None:
        return self.table.estimate(self.provider, model, usage)
