"""Phase 6 report statistics, checked against hand-computed values."""

from __future__ import annotations

import math

import pytest
from evals.metrics.stats import (
    accuracy_interval,
    bootstrap,
    cohen_kappa,
    kappa_interval,
    paired_bootstrap,
    percentile,
    reliability_class,
)


def test_bootstrap_brackets_the_mean_and_is_reproducible() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    first, again = bootstrap(values), bootstrap(values)
    assert first == again
    assert first.mean == 0.75
    assert first.n == 8
    assert first.low <= first.mean <= first.high
    constant = bootstrap([0.5] * 5)
    assert (constant.low, constant.high) == (0.5, 0.5)
    assert math.isnan(bootstrap([]).mean)


def test_paired_bootstrap_uses_only_shared_questions() -> None:
    a = {"q1": 1.0, "q2": 1.0, "q3": 0.0}
    b = {"q1": 0.0, "q2": 1.0, "q9": 1.0}
    diff = paired_bootstrap(a, b)
    assert diff.n == 2
    assert diff.mean == 0.5


def test_cohen_kappa_hand_computed() -> None:
    # 10 items: 4 yes/yes, 1 yes/no, 1 no/yes, 4 no/no. po = 0.8, pe = 0.5 -> kappa 0.6
    pairs = [(True, True)] * 4 + [(True, False), (False, True)] + [(False, False)] * 4
    assert cohen_kappa(pairs) == pytest.approx(0.6)
    assert cohen_kappa([(True, True)] * 3) == 1.0  # one class, full agreement
    assert cohen_kappa([(True, False), (False, True)]) == pytest.approx(-1.0)
    interval = kappa_interval(pairs)
    assert interval.low <= 0.6 <= interval.high
    assert interval.n == 10
    assert accuracy_interval(pairs).mean == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("kappa", "cls"),
    [
        (0.6, "main"),
        (0.59, "low_reliability_warning"),
        (0.4, "low_reliability_warning"),
        (0.39, "appendix_only"),
    ],
)
def test_reliability_class_follows_the_pre_registered_rule(kappa: float, cls: str) -> None:
    assert reliability_class(kappa) == cls


def test_percentile_matches_linear_interpolation() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10.0], 95) == 10.0
    assert percentile([0, 10], 95) == pytest.approx(9.5)
