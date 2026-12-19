"""Mean metrics per group: overall, per category and per tag (a question has many tags)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Scored:
    category: str
    tags: Sequence[str]
    metrics: Mapping[str, float]


def mean_metrics(rows: Sequence[Scored]) -> dict[str, float]:
    if not rows:
        return {}
    names = sorted({name for row in rows for name in row.metrics})
    return {
        name: sum(row.metrics[name] for row in rows if name in row.metrics)
        / sum(1 for row in rows if name in row.metrics)
        for name in names
    } | {"n": float(len(rows))}


def breakdown(rows: Iterable[Scored]) -> dict[str, dict[str, dict[str, float]]]:
    """``{"overall": {"all": ...}, "category": {cat: ...}, "tag": {tag: ...}}``.

    A question with several tags counts in each of them, so tag groups overlap and their
    sizes do not add up to the total.
    """
    rows = list(rows)
    by_category: dict[str, list[Scored]] = {}
    by_tag: dict[str, list[Scored]] = {}
    for row in rows:
        by_category.setdefault(row.category, []).append(row)
        for tag in row.tags:
            by_tag.setdefault(tag, []).append(row)
    return {
        "overall": {"all": mean_metrics(rows)},
        "category": {c: mean_metrics(r) for c, r in sorted(by_category.items())},
        "tag": {t: mean_metrics(r) for t, r in sorted(by_tag.items())},
    }
