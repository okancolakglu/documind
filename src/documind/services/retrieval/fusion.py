"""Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, 2009). A pure function.

    RRF(d) = Σ_lists 1 / (k + rank_list(d)),   rank starts at 1

Only ranks are used, never scores. That is the point: cosine similarity and ``ts_rank_cd``
live on unrelated scales, and RRF needs no normalisation or per-corpus weights. ``k`` damps the
advantage of the very top ranks (k = 60 in the original paper and ADR-0004).

Optional per-list ``weights`` scale each list's contribution (weighted RRF). Every list
defaults to weight 1, which is plain RRF and the production setting; the weights exist for the
evaluation's weighted-RRF experiment (ADR-0004), not as a tuned default.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from documind.domain.entities import ChunkHit


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    hit: ChunkHit
    rrf_score: float
    # 1-based rank in each input list; None if the chunk was not in that list.
    ranks: Mapping[str, int | None] = field(default_factory=dict)

    @property
    def best_rank(self) -> int:
        return min((r for r in self.ranks.values() if r is not None), default=10**9)

    @property
    def best_list(self) -> int:
        """Position (in ``ranks`` order) of the first list holding ``best_rank``."""
        best = self.best_rank
        return next((i for i, r in enumerate(self.ranks.values()) if r == best), 10**9)


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[ChunkHit]],
    *,
    k: int = 60,
    limit: int | None = None,
    weights: Mapping[str, float] | None = None,
) -> list[FusedCandidate]:
    """Fuse ranked lists by chunk id.

    Ties are broken deterministically: higher RRF score first, then the better single rank,
    then the list that rank comes from (``ranked_lists`` order), so the same inputs always give
    the same order. No two chunks can share all three (one list has one chunk per rank), so the
    final chunk-id key is never reached; it only keeps the sort total. Chunk ids are
    regenerated on every ingestion, so they must not decide real ties (ADR-0004).
    A chunk listed twice in one list counts once, at its best rank. The returned hit is the one
    from the first list (in ``ranked_lists`` order) that contains the chunk, so its ``score`` is
    that list's score.
    """
    if k < 0:
        msg = "k must be >= 0"
        raise ValueError(msg)
    names = list(ranked_lists)
    weight = dict.fromkeys(names, 1.0) | dict(weights or {})
    if set(weight) != set(names):
        msg = f"weights for unknown lists: {sorted(set(weight) - set(names))}"
        raise ValueError(msg)
    if any(w < 0 for w in weight.values()):
        msg = "weights must be >= 0"
        raise ValueError(msg)
    hits: dict[object, ChunkHit] = {}
    ranks: dict[object, dict[str, int | None]] = {}
    for name in names:
        for rank, hit in enumerate(ranked_lists[name], start=1):
            per_list = ranks.setdefault(hit.chunk_id, dict.fromkeys(names))
            hits.setdefault(hit.chunk_id, hit)
            if per_list[name] is None:
                per_list[name] = rank
    fused = [
        FusedCandidate(
            hit=hits[chunk_id],
            rrf_score=sum(
                weight[name] / (k + r) for name, r in chunk_ranks.items() if r is not None
            ),
            ranks=chunk_ranks,
        )
        for chunk_id, chunk_ranks in ranks.items()
    ]
    fused.sort(key=lambda c: (-c.rrf_score, c.best_rank, c.best_list, str(c.hit.chunk_id)))
    return fused if limit is None else fused[:limit]
