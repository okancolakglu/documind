"""Per-question metrics, latency percentiles and the markdown summary. Pure functions."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from evals.dataset import Question
from evals.metrics.aggregate import Scored, breakdown
from evals.metrics.retrieval import (
    RankedMatches,
    coverage_ndcg_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)

METRICS = ("hit@1", "hit@3", "hit@5", "mrr@10", "ndcg@5", "cov_ndcg@5", "recall@5")
SHORT_METRICS = ("hit@5", "mrr@10", "cov_ndcg@5", "recall@5")


def question_metrics(
    question: Question, ranked: RankedMatches, *, total_relevant: int
) -> dict[str, float]:
    assert question.gold_match is not None  # noqa: S101 - answerable questions only
    n_gold, match = len(question.gold), question.gold_match
    return {
        "hit@1": hit_at_k(ranked, 1),
        "hit@3": hit_at_k(ranked, 3),
        "hit@5": hit_at_k(ranked, 5),
        "mrr@10": mrr_at_k(ranked, 10),
        "ndcg@5": ndcg_at_k(ranked, 5, total_relevant=total_relevant),
        "cov_ndcg@5": coverage_ndcg_at_k(ranked, 5, n_gold=n_gold, gold_match=match),
        "recall@5": recall_at_k(ranked, 5, n_gold=n_gold, gold_match=match),
    }


def candidate_recall(question: Question, ranked: RankedMatches, n: int) -> float:
    """Coverage recall of the first ``n`` candidates: the ceiling for any reranker."""
    assert question.gold_match is not None  # noqa: S101
    return recall_at_k(ranked, n, n_gold=len(question.gold), gold_match=question.gold_match)


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile (no interpolation): a value that was actually observed."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_summary(samples: Mapping[str, Sequence[float]]) -> dict[str, dict[str, float]]:
    return {
        stage: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": float(len(v))}
        for stage, v in samples.items()
    }


def score_distribution(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
        "n": float(len(values)),
    }


def grouped(questions: Sequence[Question], per_question: Mapping[str, Mapping[str, float]]) -> Any:
    return breakdown(
        Scored(q.category, q.tags, per_question[q.id]) for q in questions if q.id in per_question
    )


# --------------------------------------------------------------------------- markdown


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        cells = [
            str(int(c))
            if isinstance(c, float) and h == "n"
            else _fmt(c)
            if isinstance(c, float)
            else str(c)
            for h, c in zip(headers, row, strict=False)
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def metrics_table(results: Mapping[str, Mapping[str, float]], names: Sequence[str]) -> str:
    return table(
        ["config", *names], [[cfg, *(m.get(n) for n in names)] for cfg, m in results.items()]
    )


def group_table(
    groups_by_config: Mapping[str, Mapping[str, Mapping[str, float]]], names: Sequence[str]
) -> str:
    """Rows: group; columns: config x metric."""
    configs = list(groups_by_config)
    group_names = sorted({g for groups in groups_by_config.values() for g in groups})
    headers = ["group", "n", *[f"{c} {n}" for c in configs for n in names]]
    rows = []
    for g in group_names:
        first = next(iter(groups_by_config.values())).get(g, {})
        row: list[object] = [g, int(first.get("n", 0))]
        row += [groups_by_config[c].get(g, {}).get(n) for c in configs for n in names]
        rows.append(row)
    return table(headers, rows)
