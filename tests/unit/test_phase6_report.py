"""Phase 6 report building blocks (ADR-0016): pure functions over generation records."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from evals.phase6_report import (
    _decision_of,
    abstention_block,
    favourable,
    findings_block,
    guardrail_block,
    hint_block,
    human_agreement,
    latency_block,
    retrieval_block,
)


def _rec(
    qid: str,
    config: str,
    *,
    verdict: str = "PASSED",
    expected: str = "answer",
    hit5: float = 1.0,
    variant: str = "base",
    dataset: str = "qa_v1",
    **extra: Any,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "dataset": dataset,
        "config": config,
        "variant": variant,
        "id": qid,
        "verdict": verdict,
        "expected_behavior": expected,
        "gold_answerable": expected == "answer",
        "retrieval": {"hit@5": hit5, "mrr@10": hit5, "recall@5": hit5, "cov_ndcg@5": hit5},
        "citations": [{"quote": "q"}],
        "dropped_citations": 0,
        "cited_gold": True,
        "numeric_repair": False,
        "status": 200,
        "llm_called": True,
        "latency_ms": 1000.0,
        "timings_ms": {"llm": 900.0},
        "category": "semantic",
        "tags": [],
    }
    return base | extra


def test_retrieval_block_pairs_c_against_a_and_b() -> None:
    records = [
        _rec("q1", "vector", hit5=1.0),
        _rec("q2", "vector", hit5=0.0),
        _rec("q1", "hybrid", hit5=0.0),
        _rec("q2", "hybrid", hit5=0.0),
        _rec("q1", "hybrid_rerank", hit5=1.0),
        _rec("q2", "hybrid_rerank", hit5=1.0),
    ]
    out = retrieval_block(records, "qa_v1")
    assert out["configs"]["hybrid_rerank"]["hit@5"]["mean"] == 1.0
    assert out["paired"]["C-A"]["hit@5"]["mean"] == 0.5
    assert out["paired"]["C-B"]["hit@5"]["mean"] == 1.0
    assert out["paired"]["C-B"]["hit@5"]["n"] == 2


def test_abstention_counts_rule_outcomes_and_defers_answered_qualified() -> None:
    records = [
        _rec("q1", "vector"),
        _rec("q2", "vector", verdict="NOT_ANSWERABLE"),
        _rec("q3", "vector", verdict="NO_EVIDENCE", expected="abstain"),
        _rec("q4", "vector", expected="abstain_or_qualified"),  # answered: needs the judge
    ]
    out = abstention_block(records, {})
    assert out["outcomes"] == {"correct": 2, "false_refusal": 1, "needs_judge": 1}
    assert out["accuracy"]["n"] == 3


def test_guardrails_rates() -> None:
    records = [
        _rec("q1", "hybrid_rerank", dropped_citations=1),
        _rec("q2", "hybrid_rerank", cited_gold=False, numeric_repair=True),
        _rec("q3", "hybrid_rerank", verdict="NOT_ANSWERABLE", citations=[]),
    ]
    g = guardrail_block(records)
    assert g["citation_verification_rate"] == 2 / 3
    assert g["cited_gold_rate"] == 0.5
    assert g["numeric_repair_turns"] == 1
    assert g["verdicts"] == {"PASSED": 2, "NOT_ANSWERABLE": 1}


def test_flip_decisions_include_claim_count() -> None:
    a = {"claims": [{"verdict": "supported"}, {"verdict": "not_supported"}]}
    b = {"claims": [{"verdict": "supported"}]}
    assert _decision_of("faithfulness", a) == (0.5, (True, False))
    assert _decision_of("faithfulness", b) == (1.0, (True,))
    assert _decision_of("parametric_leak", {"leak": True}) == (1.0, (True,))


def test_cpu_latency_is_an_estimate_only_for_model_stages() -> None:
    records = [
        _rec("q1", "vector"),
        _rec("q1", "hybrid"),
        _rec("q1", "hybrid_rerank", timings_ms={"llm": 900.0, "rerank": 100.0}),
    ]
    lat = latency_block(records)
    assert lat["vector"]["gpu_total_ms"]["p50"] == 1000.0
    # rerank moves to its CPU cost; the embed delta applies to every config
    assert (
        lat["hybrid_rerank"]["cpu_total_ms_estimate"]["p50"]
        > lat["vector"]["cpu_total_ms_estimate"]["p50"] + 4000
    )


def test_hint_block_compares_holdout_c_variants() -> None:
    records = [
        _rec("h1", "hybrid_rerank", dataset="holdout"),
        _rec("h1", "hybrid_rerank", dataset="holdout", variant="number_words_hint"),
        _rec("h2", "hybrid_rerank", dataset="holdout", verdict="NUMERIC_MISMATCH"),
        _rec("h2", "hybrid_rerank", dataset="holdout", variant="number_words_hint"),
    ]
    h = hint_block(records)
    assert h["n"] == 2
    assert h["verdict_changes"] == [{"id": "h2", "base": "NUMERIC_MISMATCH", "hint": "PASSED"}]


def test_leak_is_recoded_into_the_favourable_direction() -> None:
    assert favourable("faithfulness", True) is True
    assert favourable("context_recall", False) is False
    assert favourable("parametric_leak", True) is False  # yes = leak = against the system
    assert favourable("parametric_leak", False) is True


def _write_labels(tmp_path: Path, rows: list[tuple[str, str, bool, str]]) -> None:
    sample = [
        {
            "sample_id": sid,
            "item": f"qa_v1/q{i:02d}",
            "task": task,
            "index": 0,
            "text": "t",
            "judge_label": judge,
        }
        for i, (sid, task, judge, _) in enumerate(rows)
    ]
    (tmp_path / "human_sample.json").write_text(json.dumps(sample), encoding="utf-8")
    with (tmp_path / "human_labels.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "sample_id", "task", "question_to_answer", "text", "human_label"])
        for n, (sid, task, _, label) in enumerate(rows, 1):
            w.writerow([n, sid, task, "?", "t", label])


def test_constant_judge_has_zero_kappa_and_zero_catch_rate(tmp_path: Path) -> None:
    # judge: always favourable (supported, and "no leak" for the leak item)
    _write_labels(
        tmp_path,
        [
            ("a", "faithfulness", True, "yes"),
            ("b", "faithfulness", True, "no"),
            ("c", "context_recall", True, "yes"),
            ("d", "parametric_leak", False, "yes"),  # human: leak = against
        ],
    )
    rep = human_agreement(tmp_path)
    assert rep is not None
    assert rep["judge_against"] == 0
    assert rep["human_against"] == 2
    assert rep["judge_catches_human_against"] == 0
    assert rep["kappa"]["mean"] == 0.0
    assert rep["accuracy"]["mean"] == 0.5
    assert rep["degenerate_resamples"]["judge_constant"] == 1000
    assert set(rep["appendix_codings"]) == {"raw", "mixed_direction_correction"}


def test_findings_list_misses_over_refusals_and_layer2_catches() -> None:
    records = [
        _rec("h01", "hybrid_rerank", dataset="holdout"),
        _rec("h05", "hybrid_rerank", dataset="holdout", verdict="NOT_ANSWERABLE"),
        _rec("h06", "hybrid_rerank", dataset="holdout", verdict="NOT_ANSWERABLE", hit5=0.0),
        _rec(
            "h12", "hybrid_rerank", dataset="holdout", verdict="NOT_ANSWERABLE", expected="abstain"
        ),
        _rec(
            "h11",
            "hybrid_rerank",
            dataset="holdout",
            verdict="NO_EVIDENCE",
            expected="abstain",
            llm_called=False,
        ),
    ]
    f = findings_block(records, "holdout")
    assert f["n_answerable"] == 3
    assert f["retrieval_misses"] == ["h06"]
    assert f["over_refusals"] == ["h05"]
    assert f["layer2_catches"] == ["h12"]
