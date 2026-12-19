"""Reciprocal Rank Fusion: hand-computed examples."""

from __future__ import annotations

import pytest

from documind.services.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion
from tests.unit.retrieval_support import cid, hit


def names(fused: list[FusedCandidate]) -> list[str]:
    lookup = {cid(n): n for n in "abcdefgh"}
    return [lookup[c.hit.chunk_id] for c in fused]


def test_known_example_matches_hand_computation() -> None:
    # vector: a b c ; lexical: c a d   (k = 60)
    # a = 1/61 + 1/62, c = 1/63 + 1/61, b = 1/62, d = 1/63
    fused = reciprocal_rank_fusion(
        {"vector": [hit("a"), hit("b"), hit("c")], "lexical": [hit("c"), hit("a"), hit("d")]},
        k=60,
    )
    assert names(fused) == ["a", "c", "b", "d"]
    scores = {n: c.rrf_score for n, c in zip(names(fused), fused, strict=True)}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["b"] == pytest.approx(1 / 62)
    assert scores["d"] == pytest.approx(1 / 63)
    by_name = dict(zip(names(fused), fused, strict=True))
    assert by_name["a"].ranks == {"vector": 1, "lexical": 2}
    assert by_name["d"].ranks == {"vector": None, "lexical": 3}


def test_single_list_keeps_its_order() -> None:
    fused = reciprocal_rank_fusion({"vector": [hit("c"), hit("a"), hit("b")]})
    assert names(fused) == ["c", "a", "b"]
    assert [c.rrf_score for c in fused] == pytest.approx([1 / 61, 1 / 62, 1 / 63])


def test_disjoint_lists_interleave_by_rank() -> None:
    fused = reciprocal_rank_fusion(
        {"vector": [hit("a"), hit("b")], "lexical": [hit("c"), hit("d")]}
    )
    # Equal scores per rank level; the tie goes to the first list, never to the chunk id.
    assert names(fused) == ["a", "c", "b", "d"]
    assert fused[0].rrf_score == fused[1].rrf_score == pytest.approx(1 / 61)


def test_ties_prefer_the_better_single_rank_then_the_first_list() -> None:
    # A full tie (same score, same best rank) goes to the list given first: the retriever
    # passes vector first. Chunk ids change on every ingestion, so they must not decide it.
    lists = {"vector": [hit("a"), hit("b")], "lexical": [hit("b"), hit("a")]}
    assert names(reciprocal_rank_fusion(lists)) == ["a", "b"]
    assert names(reciprocal_rank_fusion(dict(reversed(list(lists.items()))))) == ["b", "a"]
    # Same score, different best rank: the candidate with a rank-1 appearance wins.
    # e: ranks (1, 4) and f: ranks (2, 2) with k = 2 -> e = 1/3 + 1/6 = 0.5, f = 1/4 + 1/4 = 0.5
    tie = reciprocal_rank_fusion(
        {
            "vector": [hit("e"), hit("f"), hit("g"), hit("h")],
            "lexical": [hit("g"), hit("f"), hit("h"), hit("e")],
        },
        k=2,
    )
    by_name = dict(zip(names(tie), tie, strict=True))
    assert by_name["e"].rrf_score == pytest.approx(by_name["f"].rrf_score)
    assert names(tie).index("e") < names(tie).index("f")


def test_duplicate_in_one_list_counts_once_at_its_best_rank() -> None:
    fused = reciprocal_rank_fusion({"vector": [hit("a"), hit("b"), hit("a")]})
    assert names(fused) == ["a", "b"]
    assert fused[0].rrf_score == pytest.approx(1 / 61)


def test_limit_and_empty_input() -> None:
    assert reciprocal_rank_fusion({"vector": [], "lexical": []}) == []
    fused = reciprocal_rank_fusion({"vector": [hit("a"), hit("b"), hit("c")]}, limit=2)
    assert names(fused) == ["a", "b"]


def test_first_list_provides_the_hit() -> None:
    fused = reciprocal_rank_fusion({"vector": [hit("a", 0.9)], "lexical": [hit("a", 0.1)]})
    assert fused[0].hit.score == 0.9


def test_negative_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="k must be"):
        reciprocal_rank_fusion({"vector": [hit("a")]}, k=-1)


def test_weighted_rrf_scales_each_list() -> None:
    # vector: a b ; lexical: b c ; lexical weight 0.5 (k = 60)
    # a = 1/61, b = 1/62 + 0.5/61, c = 0.5/62
    fused = reciprocal_rank_fusion(
        {"vector": [hit("a"), hit("b")], "lexical": [hit("b"), hit("c")]},
        weights={"lexical": 0.5},
    )
    scores = {n: c.rrf_score for n, c in zip(names(fused), fused, strict=True)}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 0.5 / 61)
    assert scores["c"] == pytest.approx(0.5 / 62)
    assert names(fused) == ["b", "a", "c"]


def test_weight_one_is_plain_rrf() -> None:
    lists = {"vector": [hit("a"), hit("b")], "lexical": [hit("c"), hit("a")]}
    plain = reciprocal_rank_fusion(lists)
    weighted = reciprocal_rank_fusion(lists, weights={"vector": 1.0, "lexical": 1.0})
    assert [(c.hit.chunk_id, c.rrf_score) for c in plain] == [
        (c.hit.chunk_id, c.rrf_score) for c in weighted
    ]


def test_weight_zero_keeps_the_chunk_but_adds_nothing() -> None:
    fused = reciprocal_rank_fusion(
        {"vector": [hit("a")], "lexical": [hit("b")]}, weights={"lexical": 0.0}
    )
    assert names(fused) == ["a", "b"]
    assert fused[1].rrf_score == 0.0


@pytest.mark.parametrize("weights", [{"lexcal": 0.5}, {"lexical": -0.1}])
def test_bad_weights_are_rejected(weights: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion({"vector": [hit("a")], "lexical": [hit("b")]}, weights=weights)


def test_tie_order_does_not_depend_on_chunk_ids() -> None:
    # Same structure, different ids (a re-ingestion): the same positions must win.
    def fuse(ids: str) -> list[int]:
        v, lexical = [hit(ids[0]), hit(ids[1])], [hit(ids[2]), hit(ids[3])]
        fused = reciprocal_rank_fusion({"vector": v, "lexical": lexical})
        order = [*v, *lexical]
        return [next(i for i, h in enumerate(order) if h.chunk_id == c.hit.chunk_id) for c in fused]

    assert fuse("abcd") == fuse("hgfe") == [0, 2, 1, 3]
