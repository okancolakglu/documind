"""Retrieval gate (ADR-0008): baseline building, fingerprint staleness, the two gate rules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from evals import gate
from evals.report import METRICS

NO_ENV: dict[str, str] = {}


def make_report(
    values: dict[str, float] | None = None, *, configs: tuple[str, ...] = ("vector", "hybrid")
) -> dict[str, Any]:
    metrics = dict.fromkeys(METRICS, 0.8) | (values or {})
    return {
        "meta": {
            "started": "2026-12-20T00:00:00+00:00",
            "git": {"sha": "abc1234", "dirty": False},
            "fake": False,
            "dataset": {"sha256": "d" * 64, "answerable": 20},
            "embedding": {"model": "m", "revision": "r"},
            "default_reranker": None,
            "rerank_max_length": 512,
            "retrieval": {"fusion_top_k": 20},
            "hnsw_ef_search": 100,
            "chunking": {"target": 450},
        },
        "results": {"any": {c: {"groups": {"overall": {"all": dict(metrics)}}} for c in configs}},
    }


def run_check(report: dict[str, Any]) -> tuple[bool, str]:
    baseline = gate.build_baseline(make_report(), tier="pr")
    return gate.check(baseline, report, gate.Rules.of(baseline, NO_ENV))


def test_baseline_records_rules_fingerprint_and_main_variant_metrics() -> None:
    baseline = gate.build_baseline(make_report({"hit@5": 0.9}), tier="pr")
    assert baseline["tier"] == "pr"
    assert baseline["rules"] == {"hit5_fail_drop": 0.04, "mrr_max_drop": 0.025}
    assert baseline["fingerprint"]["lexical_match"] == "any"
    assert baseline["fingerprint"]["dataset_sha256"] == "d" * 64
    assert set(baseline["metrics"]) == {"vector", "hybrid"}
    assert baseline["metrics"]["hybrid"]["hit@5"] == 0.9


def test_same_numbers_pass() -> None:
    ok, text = run_check(make_report())
    assert ok
    assert text.endswith("gate: PASS")


def test_one_lost_hit5_question_fails() -> None:
    ok, text = run_check(make_report({"hit@5": 0.8 - 1 / 20}))
    assert not ok
    assert "REGRESSION vector hit@5" in text


def test_hit5_drop_at_exactly_the_threshold_fails() -> None:
    assert not run_check(make_report({"hit@5": 0.8 - 0.04}))[0]


def test_one_rank_slip_in_mrr_passes_and_more_fails() -> None:
    assert run_check(make_report({"mrr@10": 0.8 - 0.5 / 20}))[0]  # one question 1 -> 2
    ok, text = run_check(make_report({"mrr@10": 0.8 - 0.03}))
    assert not ok
    assert "REGRESSION vector mrr@10" in text


def test_ungated_metrics_are_shown_but_do_not_fail() -> None:
    ok, text = run_check(make_report({"hit@1": 0.5, "ndcg@5": 0.5}))
    assert ok
    assert "| vector | hit@1 | 0.800 | 0.500 | -0.300 |  |" in text


def test_improvement_is_reported_but_passes() -> None:
    ok, text = run_check(make_report({"mrr@10": 0.9}))
    assert ok
    assert "improved vector mrr@10" in text


def test_environment_overrides_the_stored_rules() -> None:
    baseline = gate.build_baseline(make_report(), tier="pr")
    rules = gate.Rules.of(baseline, {"EVAL_GATE_HIT5_FAIL_DROP": "0.11"})
    assert rules.hit5_fail_drop == 0.11
    assert gate.check(baseline, make_report({"hit@5": 0.7}), rules)[0]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("dataset", "sha256"), "e" * 64),
        (("embedding", "revision"), "other"),
        (("retrieval", "fusion_top_k"), 30),
    ],
)
def test_changed_setup_fails_as_stale(path: tuple[str, str], value: object) -> None:
    report = make_report()
    report["meta"][path[0]][path[1]] = value
    ok, text = run_check(report)
    assert not ok
    assert "Regenerate the baseline" in text


def test_missing_config_fails() -> None:
    ok, text = run_check(make_report(configs=("vector",)))
    assert not ok
    assert "MISSING configs: ['hybrid']" in text


def test_fake_report_cannot_become_a_baseline() -> None:
    report = make_report()
    report["meta"]["fake"] = True
    with pytest.raises(ValueError, match="fake"):
        gate.build_baseline(report, tier="pr")


def test_cli_write_then_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EVAL_GATE_HIT5_FAIL_DROP", raising=False)
    monkeypatch.delenv("EVAL_GATE_MRR_MAX_DROP", raising=False)
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(make_report()), encoding="utf-8")
    baseline_path = tmp_path / "baselines" / "b.json"
    args = ["--report", str(report_path), "--baseline", str(baseline_path)]
    assert gate.main(["write", *args, "--tier", "pr"]) == 0
    assert gate.main(["check", *args]) == 0
    report_path.write_text(json.dumps(make_report({"hit@5": 0.7})), encoding="utf-8")
    assert gate.main(["check", *args]) == 1
    assert "gate: FAIL" in capsys.readouterr().out
