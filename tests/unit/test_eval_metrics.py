"""Retrieval metrics, hand-computed. log2(3) = 1.584963, log2(5) = 2.321928."""

from __future__ import annotations

import pytest
from evals.metrics.aggregate import Scored, breakdown
from evals.metrics.retrieval import (
    coverage_ndcg_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)

E: frozenset[int] = frozenset()
# Rank 2 covers gold entry 0, rank 4 covers gold entry 1.
SPLIT = [E, frozenset({0}), E, frozenset({1}), E]
# Three chunks repeating the same half of a two-part answer.
REPEAT = [frozenset({0}), frozenset({0}), frozenset({0})]


def test_hit_and_mrr_use_the_first_relevant_chunk() -> None:
    assert hit_at_k(SPLIT, 1) == 0.0
    assert hit_at_k(SPLIT, 5) == 1.0
    assert mrr_at_k(SPLIT, 10) == 0.5
    assert mrr_at_k(SPLIT, 1) == 0.0
    assert mrr_at_k([E, E], 10) == 0.0


def test_standard_ndcg_with_binary_gain() -> None:
    # dcg = 1/log2(3) + 1/log2(5) = 1.061606 ; ideal (2 relevant) = 1 + 1/log2(3) = 1.630930
    assert ndcg_at_k(SPLIT, 5, total_relevant=2) == pytest.approx(0.650920, abs=1e-6)
    assert ndcg_at_k(REPEAT, 5, total_relevant=3) == pytest.approx(1.0)
    assert ndcg_at_k(SPLIT, 5, total_relevant=0) == 0.0


def test_recall_depends_on_gold_match() -> None:
    assert recall_at_k(SPLIT, 5, n_gold=2, gold_match="any") == 1.0
    assert recall_at_k(SPLIT, 5, n_gold=2, gold_match="all") == 1.0
    assert recall_at_k(SPLIT, 3, n_gold=2, gold_match="all") == 0.5
    assert recall_at_k(SPLIT, 3, n_gold=2, gold_match="any") == 1.0
    assert recall_at_k(REPEAT, 5, n_gold=2, gold_match="all") == 0.5  # repeats add nothing
    assert recall_at_k([E, E], 5, n_gold=1, gold_match="any") == 0.0


def test_coverage_ndcg_all_rewards_new_requirements_only() -> None:
    # gains 0.5 at ranks 2 and 4: 0.5/1.584963 + 0.5/2.321928 = 0.530803
    # ideal: 0.5/1 + 0.5/1.584963 = 0.815465
    assert coverage_ndcg_at_k(SPLIT, 5, n_gold=2, gold_match="all") == pytest.approx(
        0.650920, abs=1e-6
    )
    # Standard nDCG calls REPEAT perfect; coverage nDCG: 0.5 / 0.815465
    assert coverage_ndcg_at_k(REPEAT, 5, n_gold=2, gold_match="all") == pytest.approx(
        0.613147, abs=1e-6
    )


def test_coverage_ndcg_any_is_one_requirement() -> None:
    assert coverage_ndcg_at_k(SPLIT, 5, n_gold=2, gold_match="any") == pytest.approx(
        1 / 1.584963, abs=1e-6
    )
    assert coverage_ndcg_at_k(REPEAT, 5, n_gold=2, gold_match="any") == 1.0


def test_one_chunk_covering_everything_is_clipped_to_one() -> None:
    assert coverage_ndcg_at_k([frozenset({0, 1})], 5, n_gold=2, gold_match="all") == 1.0


def test_coverage_metrics_need_gold() -> None:
    with pytest.raises(ValueError, match="gold entry"):
        recall_at_k(SPLIT, 5, n_gold=0, gold_match="all")


def test_breakdown_by_category_and_overlapping_tags() -> None:
    rows = [
        Scored("semantic", ["cross_lingual"], {"hit@5": 1.0}),
        Scored("semantic", [], {"hit@5": 0.0}),
        Scored("exact_term", ["cross_lingual", "code_in_query"], {"hit@5": 1.0}),
    ]
    report = breakdown(rows)
    assert report["overall"]["all"] == {"hit@5": pytest.approx(2 / 3), "n": 3.0}
    assert report["category"]["semantic"] == {"hit@5": 0.5, "n": 2.0}
    assert report["tag"]["cross_lingual"] == {"hit@5": 1.0, "n": 2.0}
    assert report["tag"]["code_in_query"]["n"] == 1.0


def test_nearest_rank_percentile_returns_an_observed_value() -> None:
    from evals.report import percentile

    samples = [10.0, 20.0, 30.0, 40.0, 100.0]
    assert percentile(samples, 50) == 30.0
    assert percentile(samples, 95) == 100.0  # ceil(0.95 * 5) = 5th value
    assert percentile([7.0], 95) == 7.0
    assert percentile([], 50) != percentile([], 50)  # NaN
