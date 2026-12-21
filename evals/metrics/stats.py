"""Resampling statistics and agreement measures for the Phase 6 report. Pure functions.

* Bootstrap percentile intervals, 1000 resamples, 95%, fixed seed: reproducible.
* Paired bootstrap for configuration differences (C - A, C - B): the same questions are
  resampled for both arms, so question difficulty cancels out.
* Cohen's kappa for judge vs human agreement, with a bootstrap interval over items.
* The reporting class of ADR-0016, fixed before any agreement was measured.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

RESAMPLES = 1000
SEED = 20261220

ReliabilityClass = Literal["main", "low_reliability_warning", "appendix_only"]


@dataclass(frozen=True, slots=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int

    def as_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "low": self.low, "high": self.high, "n": float(self.n)}


def _percentiles(samples: list[float]) -> tuple[float, float]:
    samples.sort()
    return samples[int(0.025 * len(samples))], samples[int(0.975 * len(samples)) - 1]


def bootstrap(values: Sequence[float], *, resamples: int = RESAMPLES, seed: int = SEED) -> Interval:
    if not values:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    n = len(values)
    means = [sum(rng.choice(values) for _ in range(n)) / n for _ in range(resamples)]
    low, high = _percentiles(means)
    return Interval(sum(values) / n, low, high, n)


def paired_bootstrap(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> Interval:
    """Mean of ``a - b`` over the questions both arms scored, with a paired interval."""
    keys = sorted(set(a) & set(b))
    return bootstrap([a[k] - b[k] for k in keys], resamples=resamples, seed=seed)


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> float:
    """Kappa of two binary raters. 1.0 when both agree everywhere on a single class (the
    chance term is then 1 and the formula is undefined)."""
    n = len(pairs)
    if n == 0:
        return float("nan")
    observed = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def kappa_interval(
    pairs: Sequence[tuple[bool, bool]], *, resamples: int = RESAMPLES, seed: int = SEED
) -> Interval:
    if not pairs:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    stats = [cohen_kappa([rng.choice(pairs) for _ in pairs]) for _ in range(resamples)]
    low, high = _percentiles(stats)
    return Interval(cohen_kappa(pairs), low, high, len(pairs))


def accuracy_interval(pairs: Sequence[tuple[bool, bool]]) -> Interval:
    return bootstrap([float(a == b) for a, b in pairs])


def reliability_class(kappa: float) -> ReliabilityClass:
    """ADR-0016, written before the agreement was known."""
    if kappa >= 0.6:
        return "main"
    if kappa >= 0.4:
        return "low_reliability_warning"
    return "appendix_only"


def percentile(values: Sequence[float], q: float) -> float:
    """Linear interpolation (numpy's default), as in /v1/metrics (``percentile_cont``)."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
