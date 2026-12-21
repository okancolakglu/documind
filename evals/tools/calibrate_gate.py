"""Calibrate ``EVIDENCE_THRESHOLD`` from a retrieval report (ADR-0005, Calibration result).

    uv run python -m evals.tools.calibrate_gate --report evals/reports/nightly-final/report.json

Input: the top rerank score per question of config C (``hybrid_rerank``), which the runner
stores under ``results.<variant>.hybrid_rerank.top_rerank``. No model runs here.

For each threshold from 0.05 to 0.70 (step 0.05):

* correct-refusal rate: unanswerable questions whose score is below the threshold;
* false-refusal rate: answerable questions below it;
* off-topic refusal rate: the ``off_topic`` unanswerables only. That is the gate's job; the
  ``topic_exists`` ones (q22, q23) score like answerable questions and are left to the
  ``answerable`` flag and citation verification.

Selection is conservative: wrongly refusing an answerable question costs more than sending an
off-topic one to the LLM (which the later layers can still refuse), so the objective is
``correct_refusal - FALSE_REFUSAL_WEIGHT * false_refusal``, ties go to the **lower** threshold.

The result is in-sample (n = 25, the same questions that chose the reranker in ADR-0012) and
valid only for the reranker model and revision recorded in the report.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evals.corpus import DATASET_PATH
from evals.dataset import Question, content_sha256, load

FALSE_REFUSAL_WEIGHT = 2.0
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(1, 15))  # 0.05 .. 0.70


@dataclass(frozen=True, slots=True)
class Scored:
    id: str
    answerable: bool
    tags: tuple[str, ...]
    top: float


@dataclass(frozen=True, slots=True)
class SweepRow:
    threshold: float
    correct_refusal: float
    false_refusal: float
    off_topic_refusal: float
    objective: float
    refused: tuple[str, ...]


def sweep(
    items: Sequence[Scored],
    thresholds: Sequence[float] = THRESHOLDS,
    weight: float = FALSE_REFUSAL_WEIGHT,
) -> list[SweepRow]:
    unanswerable = [i for i in items if not i.answerable]
    answerable = [i for i in items if i.answerable]
    off_topic = [i for i in unanswerable if "off_topic" in i.tags]
    rows = []
    for t in thresholds:
        refused = [i for i in items if i.top < t]

        def rate(group: Sequence[Scored], refused: list[Scored] = refused) -> float:
            return sum(i in refused for i in group) / len(group) if group else 0.0

        cr, fr = rate(unanswerable), rate(answerable)
        rows.append(
            SweepRow(
                threshold=t,
                correct_refusal=round(cr, 4),
                false_refusal=round(fr, 4),
                off_topic_refusal=round(rate(off_topic), 4),
                objective=round(cr - weight * fr, 4),
                refused=tuple(i.id for i in refused),
            )
        )
    return rows


def choose(rows: Sequence[SweepRow]) -> SweepRow:
    """Best objective; on ties the lowest threshold (fewer answerable questions at risk)."""
    best = max(r.objective for r in rows)
    return min((r for r in rows if r.objective == best), key=lambda r: r.threshold)


def scored_items(report: dict[str, Any], questions: Sequence[Question]) -> list[Scored]:
    variant = next(iter(report["results"]))
    tops = report["results"][variant]["hybrid_rerank"]["top_rerank"]["per_question"]
    by_id = {q.id: q for q in questions}
    return [
        Scored(
            id=row["id"],
            answerable=bool(row["answerable"]),
            tags=tuple(by_id[row["id"]].tags),
            top=float(row["top"]),
        )
        for row in tops
    ]


def markdown(rows: Sequence[SweepRow], chosen: SweepRow, items: Sequence[Scored]) -> str:
    lines = [
        "| threshold | correct refusal | false refusal | off-topic refusal | objective | refused |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = " **(chosen)**" if r is chosen else ""
        lines.append(
            f"| {r.threshold:.2f}{mark} | {r.correct_refusal:.2f} | {r.false_refusal:.2f} | "
            f"{r.off_topic_refusal:.2f} | {r.objective:.2f} | {', '.join(r.refused) or '-'} |"
        )
    lines += [
        "",
        "| question | answerable | tags | top score | at chosen threshold |",
        "|---|---|---|---|---|",
    ]
    for i in sorted(items, key=lambda i: -i.top):
        verdict = "refused (no LLM call)" if i.top < chosen.threshold else "to LLM"
        lines.append(
            f"| {i.id} | {'yes' if i.answerable else 'no'} | {', '.join(i.tags) or '-'} | "
            f"{i.top:.3f} | {verdict} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="write calibration.json/md here")
    parser.add_argument(
        "--dataset", type=Path, default=DATASET_PATH, help="the dataset the report was run on"
    )
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    questions = load(args.dataset)
    dataset_sha = content_sha256(args.dataset)
    if report["meta"]["dataset"]["sha256"] != dataset_sha:
        print("dataset changed since the report was written; re-run the eval", file=sys.stderr)
        return 2
    items = scored_items(report, questions)
    rows = sweep(items)
    chosen = choose(rows)
    reranker = report["meta"]["default_reranker"]
    identity = f"{reranker['model']}@{reranker['revision']}"
    table = markdown(rows, chosen, items)
    print(f"reranker: {identity}\ndataset sha256: {dataset_sha}\n")
    print(table)
    print(f"\nchosen EVIDENCE_THRESHOLD = {chosen.threshold:.2f}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        payload = {
            "reranker": identity,
            "dataset_sha256": dataset_sha,
            "report_git": report["meta"]["git"],
            "false_refusal_weight": FALSE_REFUSAL_WEIGHT,
            "chosen": asdict(chosen),
            "sweep": [asdict(r) for r in rows],
        }
        (args.out / "calibration.json").write_text(json.dumps(payload, indent=2), "utf-8")
        (args.out / "calibration.md").write_text(table + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
