"""Retrieval metrics over one ranked list (ADR-0008, ADR-0013). Pure functions.

Input: ``ranked`` holds, for each returned chunk in rank order, the set of gold-entry indexes
that chunk satisfies (``evals.relevance.matched_gold``). An empty set means "not relevant".

Two families:

* **Chunk-level** (Hit@k, MRR@k, standard nDCG@k): a chunk is relevant when it satisfies any
  gold entry. These are the usual IR metrics and are comparable to other work.
* **Coverage-level** (Recall@k, coverage nDCG@k): measured against the question's
  *requirements*, which depend on ``gold_match``.
  - ``any``: one requirement. Any single gold entry satisfies it, as in q08, where page 14 or
    page 33 alone is enough.
  - ``all``: one requirement per gold entry. A multi-section answer needs every part.
  Standard nDCG rewards three chunks that all repeat the first half of a two-part answer.
  Coverage nDCG gives no credit for repeats: only *newly* covered requirements earn gain.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

RankedMatches = Sequence[frozenset[int] | set[int]]
GoldMatch = Literal["any", "all"]


def _discount(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def first_relevant_rank(ranked: RankedMatches, k: int | None = None) -> int | None:
    for rank, matched in enumerate(ranked[:k] if k else ranked, start=1):
        if matched:
            return rank
    return None


def hit_at_k(ranked: RankedMatches, k: int) -> float:
    return 1.0 if first_relevant_rank(ranked, k) is not None else 0.0


def mrr_at_k(ranked: RankedMatches, k: int) -> float:
    rank = first_relevant_rank(ranked, k)
    return 0.0 if rank is None else 1.0 / rank


def ndcg_at_k(ranked: RankedMatches, k: int, *, total_relevant: int) -> float:
    """Binary-gain nDCG. ``total_relevant`` = relevant chunks in the whole collection, so the
    ideal ranking puts min(total_relevant, k) relevant chunks first."""
    if total_relevant <= 0:
        return 0.0
    dcg = sum(_discount(r) for r, m in enumerate(ranked[:k], start=1) if m)
    ideal = sum(_discount(r) for r in range(1, min(total_relevant, k) + 1))
    return dcg / ideal


def _requirements(n_gold: int, gold_match: GoldMatch) -> int:
    if n_gold <= 0:
        msg = "a question with retrieval metrics needs at least one gold entry"
        raise ValueError(msg)
    return 1 if gold_match == "any" else n_gold


def _new_coverage(ranked: RankedMatches, k: int, gold_match: GoldMatch) -> list[int]:
    """Requirements newly covered at each rank 1..k."""
    seen: set[int] = set()
    gains = []
    for matched in ranked[:k]:
        if gold_match == "any":
            new = 1 if matched and not seen else 0
            if matched:
                seen.add(0)
        else:
            fresh = set(matched) - seen
            seen |= fresh
            new = len(fresh)
        gains.append(new)
    return gains


def recall_at_k(ranked: RankedMatches, k: int, *, n_gold: int, gold_match: GoldMatch) -> float:
    """Share of the question's requirements covered by the top-k."""
    required = _requirements(n_gold, gold_match)
    return sum(_new_coverage(ranked, k, gold_match)) / required


def coverage_ndcg_at_k(
    ranked: RankedMatches, k: int, *, n_gold: int, gold_match: GoldMatch
) -> float:
    """nDCG where the gain at a rank is the share of requirements it *newly* covers.

    Ideal: one new requirement per rank (``all``) or the single requirement at rank 1
    (``any``). A chunk that covers two requirements at once can beat that ideal, so the score
    is clipped to 1.
    """
    required = _requirements(n_gold, gold_match)
    gains = _new_coverage(ranked, k, gold_match)
    dcg = sum(g / required * _discount(r) for r, g in enumerate(gains, start=1))
    ideal = sum(1 / required * _discount(r) for r in range(1, min(required, k) + 1))
    return min(1.0, dcg / ideal)
