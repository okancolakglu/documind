"""Retrieval regression gate (ADR-0008): compare an eval report with a committed baseline.

    python -m evals.gate check --report evals/reports/<ts>/report.json \\
        --baseline evals/baselines/retrieval_baseline.minilm.json
    python -m evals.gate write --report evals/reports/<ts>/report.json \\
        --baseline evals/baselines/retrieval_baseline.minilm.json --tier pr

A baseline is only comparable with a run of the same setup. The *fingerprint* records every
input that changes the numbers: dataset hash, embedding and reranker revisions, retrieval and
chunking settings, and the lexical match mode. A fingerprint mismatch fails the check with
"regenerate the baseline", because comparing different setups would be meaningless.

Gate rules (ADR-0008), per config, over the answerable questions:

* **Hit@5 drops by >= ``hit5_fail_drop``** (default 0.04). One lost question is 1/20 = 0.05,
  so any lost Hit@5 question fails.
* **MRR@10 drops by > ``mrr_max_drop``** (default 0.025 = 0.5/20). This tolerates one gold
  chunk slipping from rank 1 to rank 2 on one question, and fails on anything larger.

The run is deterministic, so the tolerances do not absorb noise; they set the smallest change
worth failing a PR for. The values are stored in the baseline and can be overridden with
``EVAL_GATE_HIT5_FAIL_DROP`` / ``EVAL_GATE_MRR_MAX_DROP``. The other metrics are printed with
their deltas but do not gate. Improvements are reported, so the baseline can be raised
deliberately (never automatically).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.report import METRICS

HIT5_FAIL_DROP = 0.04
MRR_MAX_DROP = 0.025
EPSILON = 1e-9  # so float error in k/20 cannot flip a comparison
FINGERPRINT_META = (
    "embedding",
    "default_reranker",
    "rerank_max_length",
    "retrieval",
    "hnsw_ef_search",
    "chunking",
)


@dataclass(frozen=True, slots=True)
class Finding:
    config: str
    metric: str
    baseline: float
    actual: float

    @property
    def delta(self) -> float:
        return self.actual - self.baseline


def main_variant(report: dict[str, Any]) -> str:
    return str(next(iter(report["results"])))


def fingerprint(report: dict[str, Any]) -> dict[str, Any]:
    meta = report["meta"]
    if meta.get("fake"):
        msg = "a fake-provider report cannot be a baseline"
        raise ValueError(msg)
    return {
        "dataset_sha256": meta["dataset"]["sha256"],
        "lexical_match": main_variant(report),
        **{key: meta[key] for key in FINGERPRINT_META},
    }


def overall_metrics(report: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Answerable-question averages of the main variant, per config."""
    main = report["results"][main_variant(report)]
    return {
        config: {m: float(entry["groups"]["overall"]["all"][m]) for m in METRICS}
        for config, entry in main.items()
    }


@dataclass(frozen=True, slots=True)
class Rules:
    hit5_fail_drop: float = HIT5_FAIL_DROP
    mrr_max_drop: float = MRR_MAX_DROP

    @classmethod
    def of(cls, baseline: dict[str, Any], env: dict[str, str] | None = None) -> Rules:
        env = dict(os.environ) if env is None else env
        stored = baseline["rules"]
        return cls(
            hit5_fail_drop=float(env.get("EVAL_GATE_HIT5_FAIL_DROP", stored["hit5_fail_drop"])),
            mrr_max_drop=float(env.get("EVAL_GATE_MRR_MAX_DROP", stored["mrr_max_drop"])),
        )

    def fails(self, metric: str, delta: float) -> bool:
        if metric == "hit@5":
            return -delta >= self.hit5_fail_drop - EPSILON
        if metric == "mrr@10":
            return -delta > self.mrr_max_drop + EPSILON
        return False


GATED = ("hit@5", "mrr@10")


def build_baseline(
    report: dict[str, Any], *, tier: str, rules: Rules | None = None
) -> dict[str, Any]:
    meta = report["meta"]
    rules = rules or Rules()
    return {
        "tier": tier,
        "rules": {"hit5_fail_drop": rules.hit5_fail_drop, "mrr_max_drop": rules.mrr_max_drop},
        "fingerprint": fingerprint(report),
        "metrics": overall_metrics(report),
        "generated_from": {
            "started": meta["started"],
            "git": meta["git"],
            "answerable_questions": meta["dataset"]["answerable"],
        },
    }


def fingerprint_diff(baseline: dict[str, Any], report: dict[str, Any]) -> list[str]:
    expected, actual = baseline["fingerprint"], fingerprint(report)
    return sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))


def compare(
    baseline: dict[str, Any], report: dict[str, Any], rules: Rules
) -> tuple[list[Finding], list[Finding], list[str]]:
    """(regressions on gated metrics, improvements on gated metrics, missing configs)."""
    actual = overall_metrics(report)
    regressions: list[Finding] = []
    improvements: list[Finding] = []
    missing = [c for c in baseline["metrics"] if c not in actual]
    for config, metrics in baseline["metrics"].items():
        if config not in actual:
            continue
        for metric in GATED:
            finding = Finding(config, metric, float(metrics[metric]), actual[config][metric])
            if rules.fails(metric, finding.delta):
                regressions.append(finding)
            elif finding.delta > EPSILON:
                improvements.append(finding)
    return regressions, improvements, missing


def check(
    baseline: dict[str, Any], report: dict[str, Any], rules: Rules | None = None
) -> tuple[bool, str]:
    stale = fingerprint_diff(baseline, report)
    if stale:
        return False, (
            f"baseline fingerprint differs in {stale}: the setup changed, so the numbers are "
            "not comparable. Regenerate the baseline deliberately (python -m evals.gate write)."
        )
    rules = rules or Rules.of(baseline)
    regressions, improvements, missing = compare(baseline, report, rules)
    actual = overall_metrics(report)
    lines = [
        f"tier {baseline['tier']}: fail if Hit@5 drops >= {rules.hit5_fail_drop} "
        f"or MRR@10 drops > {rules.mrr_max_drop} (other metrics are informational)",
        "",
        "| config | metric | baseline | actual | delta | gated |",
        "|---|---|---|---|---|---|",
    ]
    for config, metrics in baseline["metrics"].items():
        for metric, expected in metrics.items():
            got = actual.get(config, {}).get(metric)
            cell = "missing | —" if got is None else f"{got:.3f} | {got - expected:+.3f}"
            gated = "yes" if metric in GATED else ""
            lines.append(f"| {config} | {metric} | {expected:.3f} | {cell} | {gated} |")
    for f in regressions:
        lines.append(f"REGRESSION {f.config} {f.metric}: {f.baseline:.3f} -> {f.actual:.3f}")
    for f in improvements:
        lines.append(f"improved {f.config} {f.metric}: {f.baseline:.3f} -> {f.actual:.3f}")
    if missing:
        lines.append(f"MISSING configs: {missing}")
    ok = not regressions and not missing
    lines.append("gate: PASS" if ok else "gate: FAIL")
    return ok, "\n".join(lines)


def _read(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "write"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--report", type=Path, required=True)
        cmd.add_argument("--baseline", type=Path, required=True)
        if name == "write":
            cmd.add_argument("--tier", choices=["pr", "nightly"], required=True)
            cmd.add_argument("--hit5-fail-drop", type=float, default=HIT5_FAIL_DROP)
            cmd.add_argument("--mrr-max-drop", type=float, default=MRR_MAX_DROP)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = _read(args.report)
    if args.command == "write":
        rules = Rules(hit5_fail_drop=args.hit5_fail_drop, mrr_max_drop=args.mrr_max_drop)
        baseline = build_baseline(report, tier=args.tier, rules=rules)
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"baseline written: {args.baseline}")
        return 0
    ok, text = check(_read(args.baseline), report)
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
