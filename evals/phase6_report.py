"""Phase 6 full-eval report (ADR-0008, ADR-0016): one report.json + summary.md from the run dir.

Inputs, all produced by ``python -m evals.full``:

* ``generations.jsonl``: answers of every dataset x config x variant, with retrieval metrics,
  guardrail verdicts, timings and tokens (stage 1).
* ``verdicts.jsonl``: the **frozen** judge verdicts. Every reported judge number comes from here.
* ``relevancy.jsonl``: Answer Relevancy cosines (bge-m3, after the judge left the GPU).
* ``human_sample.json`` + ``human_labels.csv``: the blind human labels (kappa).
* ``flip_sample.json`` + ``verdicts_flip.jsonl``: the second judge pass (flip rate). It never
  replaces a frozen verdict.

Every metric carries its n; judge errors are counted, never scored as 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.dataset import content_sha256
from evals.generate import DATASETS, HINT_VARIANT
from evals.judges.store import JudgmentStore
from evals.judges.tasks import (
    ContextRecallOutput,
    FaithfulnessOutput,
    ParametricLeakOutput,
    QualifiedAbstentionOutput,
)
from evals.judging import (
    JUDGED_CONFIG,
    Job,
    all_jobs,
    load_generations,
    make_judge,
    questions_by_key,
)
from evals.metrics.judge import abstention_outcome, answered, context_recall, faithfulness
from evals.metrics.stats import (
    RESAMPLES,
    SEED,
    Interval,
    accuracy_interval,
    bootstrap,
    kappa_interval,
    paired_bootstrap,
    percentile,
    reliability_class,
)
from evals.runner import git_state, log

CONFIGS = ("vector", "hybrid", "hybrid_rerank")
LABEL = {"vector": "A vector", "hybrid": "B hybrid", "hybrid_rerank": "C hybrid_rerank"}
RETRIEVAL_KEYS = ("hit@5", "mrr@10", "recall@5", "cov_ndcg@5")
# docs/gpu-measurement.md (Phase 5, production adapters): the stages that move to the CPU.
CPU_RERANK_P50_MS = 4313.0
CPU_EMBED_P50_MS = 58.4
GPU_RERANK_BENCH_P50_MS = 109.3
GPU_EMBED_BENCH_P50_MS = 11.2

Record = dict[str, Any]


def _iv(interval: Interval) -> dict[str, float]:
    return {
        k: round(v, 4) if isinstance(v, float) and not math.isnan(v) else v
        for k, v in interval.as_dict().items()
    }


def _fmt(interval: Mapping[str, float] | None, digits: int = 3) -> str:
    if not interval or interval.get("n", 0) == 0:
        return "—"
    mean, low, high = interval["mean"], interval["low"], interval["high"]
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}] (n={int(interval['n'])})"


# ------------------------------------------------------------------------------ selection


def select(
    records: Iterable[Record], dataset: str, config: str, variant: str = "base"
) -> list[Record]:
    return [
        r
        for r in records
        if r["dataset"] == dataset and r["config"] == config and r["variant"] == variant
    ]


# ------------------------------------------------------------------------------ retrieval


def retrieval_block(records: Sequence[Record], dataset: str) -> dict[str, Any]:
    """Bootstrap CIs per config on answerable questions, paired C-A and C-B."""
    per: dict[str, dict[str, dict[str, float]]] = {}
    out: dict[str, Any] = {"configs": {}, "paired": {}}
    for config in CONFIGS:
        rows = [r for r in select(records, dataset, config) if r["gold_answerable"]]
        per[config] = {
            key: {r["id"]: float(r["retrieval"][key]) for r in rows} for key in RETRIEVAL_KEYS
        }
        out["configs"][config] = {
            key: _iv(bootstrap(list(per[config][key].values()))) for key in RETRIEVAL_KEYS
        }
    for other in ("vector", "hybrid"):
        out["paired"][f"C-{'A' if other == 'vector' else 'B'}"] = {
            key: _iv(paired_bootstrap(per["hybrid_rerank"][key], per[other][key]))
            for key in RETRIEVAL_KEYS
        }
    return out


def breakdown(records: Sequence[Record], dataset: str) -> dict[str, Any]:
    """hit@5 and abstention accuracy per category and per tag, every config."""
    out: dict[str, Any] = {"category": {}, "tag": {}}
    for config in CONFIGS:
        rows = select(records, dataset, config)
        groups: dict[tuple[str, str], list[Record]] = defaultdict(list)
        for r in rows:
            groups[("category", r["category"])].append(r)
            for tag in r["tags"]:
                groups[("tag", tag)].append(r)
        for (kind, name), members in sorted(groups.items()):
            hits = [float(m["retrieval"]["hit@5"]) for m in members if m["gold_answerable"]]
            correct = [
                float(abstention_outcome(m["expected_behavior"], m["verdict"]) == "correct")
                for m in members
                if not needs_judge(m)
            ]
            out[kind].setdefault(name, {})[config] = {
                "n": len(members),
                "hit@5": sum(hits) / len(hits) if hits else None,
                "n_answerable": len(hits),
                "abstention_accuracy": sum(correct) / len(correct) if correct else None,
            }
    return out


# ------------------------------------------------------------------------------ guardrails


def needs_judge(record: Record) -> bool:
    return record["expected_behavior"] == "abstain_or_qualified" and answered(record["verdict"])


def abstention_block(
    records: Sequence[Record], qualified: Mapping[tuple[str, str], QualifiedAbstentionOutput | None]
) -> dict[str, Any]:
    """Rule-based abstention accuracy; an answered abstain_or_qualified question uses the
    judge's verdict (config C only), else it is counted as `needs_judge`."""
    outcomes: Counter[str] = Counter()
    scores: list[float] = []
    for r in records:
        verdict = None
        if needs_judge(r):
            key = (r["dataset"], r["id"])
            if r["config"] != JUDGED_CONFIG or key not in qualified:
                outcomes["needs_judge"] += 1
                continue
            verdict = qualified[key]
            if verdict is None:
                outcomes["judge_error"] += 1
                continue
        outcome = abstention_outcome(r["expected_behavior"], r["verdict"], verdict)
        assert outcome is not None  # noqa: S101 - None only without a judge verdict
        outcomes[outcome] += 1
        scores.append(float(outcome == "correct"))
    return {"accuracy": _iv(bootstrap(scores)), "outcomes": dict(outcomes)}


def guardrail_block(records: Sequence[Record]) -> dict[str, Any]:
    answered_rows = [r for r in records if answered(r["verdict"])]
    kept = sum(len(r["citations"]) for r in records)
    dropped = sum(r["dropped_citations"] for r in records)
    gold = [r for r in answered_rows if r["gold_answerable"] and r["cited_gold"] is not None]
    return {
        "n": len(records),
        "verdicts": dict(Counter(r["verdict"] for r in records)),
        "llm_called": sum(bool(r["llm_called"]) for r in records),
        "answered": len(answered_rows),
        "citations_kept": kept,
        "citations_dropped": dropped,
        "citation_verification_rate": kept / (kept + dropped) if kept + dropped else None,
        "cited_gold_rate": (sum(bool(r["cited_gold"]) for r in gold) / len(gold)) if gold else None,
        "n_cited_gold": len(gold),
        "numeric_repair_turns": sum(bool(r["numeric_repair"]) for r in records),
        "numeric_mismatch": sum(r["verdict"] == "NUMERIC_MISMATCH" for r in records),
    }


# ------------------------------------------------------------------------------ judge metrics


def stored_values(
    run_dir: Path, args: argparse.Namespace, store_name: str
) -> tuple[list[Job], dict[str, Record | None]]:
    """item -> stored record (None if absent) for every C job."""
    store = JudgmentStore(run_dir / store_name)
    judge = make_judge(args, store)
    jobs = all_jobs(run_dir, args.datasets)
    return jobs, {j.item: store.get(judge.key(j.task, j.inputs)) for j in jobs}


def judge_block(
    jobs: Sequence[Job], stored: Mapping[str, Record | None], relevancy: Sequence[Record]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dataset in [*sorted({j.dataset for j in jobs}), "all"]:
        mine = [j for j in jobs if dataset in ("all", j.dataset)]
        block: dict[str, Any] = {}
        scorers: tuple[tuple[str, Callable[[Record], float | None]], ...] = (
            ("faithfulness", lambda v: faithfulness(FaithfulnessOutput.model_validate(v))),
            ("context_recall", lambda v: context_recall(ContextRecallOutput.model_validate(v))),
        )
        for task, score in scorers:
            values: list[float] = []
            errors = missing = empty = 0
            for job in (j for j in mine if j.task.name == task):
                rec = stored.get(job.item)
                if rec is None:
                    missing += 1
                elif rec["status"] != "ok":
                    errors += 1
                else:
                    s = score(rec["value"])
                    if s is None:
                        empty += 1
                    else:
                        values.append(s)
            block[task] = {
                "score": _iv(bootstrap(values)),
                "judge_error": errors,
                "missing": missing,
                "no_claims": empty,
            }
        rel = [r for r in relevancy if dataset in ("all", r["item"].split("/")[0])]
        rel_scores = [r["score"] for r in rel if r["status"] == "ok"]
        block["answer_relevancy"] = {
            "score": _iv(bootstrap(rel_scores)),
            "noncommittal": sum(bool(r.get("noncommittal")) for r in rel),
            "judge_error_or_missing": sum(r["status"] != "ok" for r in rel),
        }
        leaks = [stored.get(j.item) for j in mine if j.task.name == "parametric_leak"]
        ok = [
            ParametricLeakOutput.model_validate(r["value"])
            for r in leaks
            if r and r["status"] == "ok"
        ]
        block["parametric_leak"] = {
            "n": len(ok),
            "leaks": sum(o.leak for o in ok),
            "judge_error_or_missing": len(leaks) - len(ok),
            "statements": [o.leaked_statement for o in ok if o.leak],
        }
        out[dataset] = block
    return out


def qualified_verdicts(
    jobs: Sequence[Job], stored: Mapping[str, Record | None]
) -> dict[tuple[str, str], QualifiedAbstentionOutput | None]:
    out: dict[tuple[str, str], QualifiedAbstentionOutput | None] = {}
    for job in jobs:
        if job.task.name != "qualified_abstention":
            continue
        rec = stored.get(job.item)
        out[(job.dataset, job.qid)] = (
            QualifiedAbstentionOutput.model_validate(rec["value"])
            if rec and rec["status"] == "ok"
            else None
        )
    return out


# ------------------------------------------------------------------------------ agreement


TURKISH_LETTERS = frozenset("çğıöşüâîûÇĞİÖŞÜ")
# The label sheet asked one yes/no question per task. For parametric_leak "yes" means a leak,
# which is against the system; for the other tasks "yes" (supported / attributed) is in its
# favour. The raw codes therefore mix two directions in one column.
AGAINST_WHEN_YES = frozenset({"parametric_leak"})


def favourable(task: str, yes: bool) -> bool:
    """One direction for every task: is the decision in the system's favour?"""
    return not yes if task in AGAINST_WHEN_YES else yes


def _agreement(pairs: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    kappa = kappa_interval(pairs)
    return {
        "accuracy": _iv(accuracy_interval(pairs)),
        "kappa": _iv(kappa),
        "class": reliability_class(kappa.mean),
    }


def degenerate_resamples(
    pairs: Sequence[tuple[bool, bool]], *, resamples: int = RESAMPLES, seed: int = SEED
) -> dict[str, int]:
    """Replays the resamples of ``kappa_interval`` (same seed, same draws) and counts those in
    which a rater is constant. Judge constant, human not: chance agreement equals observed
    agreement, kappa is exactly 0. Both constant: kappa is undefined and ``cohen_kappa``
    returns 1.0 by convention, so these are counted and reported."""
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    judge_constant = both_constant = 0
    for _ in range(resamples):
        draw = [rng.choice(pairs) for _ in pairs]
        j = {a for a, _ in draw}
        h = {b for _, b in draw}
        judge_constant += int(len(j) == 1)
        both_constant += int(len(j) == 1 and len(h) == 1)
    return {
        "resamples": resamples,
        "judge_constant": judge_constant,
        "both_constant": both_constant,
    }


def human_agreement(
    run_dir: Path, questions: Mapping[tuple[str, str], Any] | None = None
) -> dict[str, Any] | None:
    """Judge vs the blind human labels (ADR-0016).

    Main numbers use the consistent coding "is the decision in the system's favour?" for both
    raters. The raw coding (yes/no as asked, two directions mixed) and the mixed-direction
    correction (only the human leak codes flipped) are kept for transparency; the latter is
    invalid. The coding was fixed after the results were seen: it corrects the measuring
    instrument, it does not change a label."""
    sample_path, labels_path = run_dir / "human_sample.json", run_dir / "human_labels.csv"
    if not sample_path.exists() or not labels_path.exists():
        return None
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    with labels_path.open(encoding="utf-8", newline="") as fh:
        human = {row["sample_id"]: row["human_label"].strip().lower() for row in csv.DictReader(fh)}
    unlabeled = sorted(
        d["sample_id"] for d in sample if human.get(d["sample_id"]) not in ("yes", "no")
    )
    if unlabeled:
        return {"status": "incomplete", "unlabeled": unlabeled}
    items = sorted(sample, key=lambda d: d["sample_id"])
    raw = [(bool(d["judge_label"]), human[d["sample_id"]] == "yes") for d in items]
    mixed = [
        (j, not h if d["task"] in AGAINST_WHEN_YES else h)
        for d, (j, h) in zip(items, raw, strict=True)
    ]
    fav = [
        (favourable(d["task"], j), favourable(d["task"], h))
        for d, (j, h) in zip(items, raw, strict=True)
    ]
    human_against = [i for i, (_, h) in enumerate(fav) if not h]
    by_task: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "agree": 0, "judge_against": 0, "human_against": 0}
    )
    by_language: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "agree": 0})
    rows = []
    for d, (j, h) in zip(items, fav, strict=True):
        slot = by_task[d["task"]]
        slot["n"] += 1
        slot["agree"] += int(j == h)
        slot["judge_against"] += int(not j)
        slot["human_against"] += int(not h)
        dataset, qid = d["item"].split("/")[:2]
        q = (questions or {}).get((dataset, qid))
        text_lang = (
            ("tr" if q is not None and TURKISH_LETTERS & set(q.question) else "en")
            if q is not None
            else None
        )
        group = None
        if q is not None:
            group = "cross_lingual" if text_lang != q.collection else f"same_{text_lang}"
            by_language[group]["n"] += 1
            by_language[group]["agree"] += int(j == h)
        rows.append(
            {
                "sample_id": d["sample_id"],
                "task": d["task"],
                "judge_favourable": j,
                "human_favourable": h,
                "language": group,
            }
        )
    return {
        "status": "ok",
        "n": len(fav),
        "coding": "favourable to the system (supported / attributed / no leak)",
        "coding_note": (
            "Fixed after the results were seen. The label sheet asked parametric_leak with "
            "'yes' = leak (against the system) and the other tasks with 'yes' = in its favour. "
            "The fix recodes both raters into one direction; no label was changed."
        ),
        **_agreement(fav),
        "judge_against": sum(not j for j, _ in fav),
        "human_against": len(human_against),
        "judge_catches_human_against": sum(not fav[i][0] for i in human_against),
        "degenerate_resamples": degenerate_resamples(fav),
        "confusion": {
            "judge_fav_human_fav": sum(j and h for j, h in fav),
            "judge_fav_human_against": sum(j and not h for j, h in fav),
            "judge_against_human_fav": sum(not j and h for j, h in fav),
            "judge_against_human_against": sum(not j and not h for j, h in fav),
        },
        "by_task": dict(by_task),
        "by_language": dict(by_language),
        "disagreements": [
            r["sample_id"] for r in rows if r["judge_favourable"] != r["human_favourable"]
        ],
        "items": rows,
        "appendix_codings": {
            "raw": _agreement(raw)
            | {"note": "yes/no as asked; two opposite directions in one column"},
            "mixed_direction_correction": _agreement(mixed)
            | {
                "note": "invalid: only the human leak codes flipped, the judge leak codes "
                "left as 'leak = yes'; the two raters are then coded in opposite directions"
            },
        },
    }


def _decision_of(task: str, value: Record) -> tuple[float | None, tuple[bool, ...]]:
    """Score and the ordered binary decisions of one judgment, for flip comparison."""
    if task == "faithfulness":
        flags = tuple(c["verdict"] == "supported" for c in value["claims"])
    elif task == "context_recall":
        flags = tuple(bool(s["attributed"]) for s in value["statements"])
    elif task == "answer_relevancy":
        flags = (bool(value["noncommittal"]),)
    elif task == "parametric_leak":
        flags = (bool(value["leak"]),)
    else:
        flags = (value["verdict"] == "qualified",)
    score = sum(flags) / len(flags) if flags else None
    return score, flags


def flip_block(
    run_dir: Path,
    jobs: Sequence[Job],
    first: Mapping[str, Record | None],
    second: Mapping[str, Record | None],
) -> dict[str, Any] | None:
    """Per task: share of re-judged items whose decision changed between the two passes.

    A judgment "flips" when its binary decisions differ (claim count included). For the
    score-type tasks the mean absolute score change is given too."""
    sample_path = run_dir / "flip_sample.json"
    if not sample_path.exists():
        return None
    items = set(json.loads(sample_path.read_text(encoding="utf-8")))
    per: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "flipped": 0, "count_changed": 0, "abs_delta": [], "errors": 0}
    )
    for job in (j for j in jobs if j.item in items):
        a, b = first.get(job.item), second.get(job.item)
        slot = per[job.task.name]
        if not a or not b or a["status"] != "ok" or b["status"] != "ok":
            slot["errors"] += 1
            continue
        sa, fa = _decision_of(job.task.name, a["value"])
        sb, fb = _decision_of(job.task.name, b["value"])
        slot["n"] += 1
        slot["flipped"] += int(fa != fb)
        slot["count_changed"] += int(len(fa) != len(fb))
        if sa is not None and sb is not None:
            slot["abs_delta"].append(abs(sa - sb))
    out: dict[str, Any] = {}
    for task, slot in sorted(per.items()):
        deltas = slot.pop("abs_delta")
        out[task] = slot | {
            "flip_rate": slot["flipped"] / slot["n"] if slot["n"] else None,
            "mean_abs_score_delta": sum(deltas) / len(deltas) if deltas else None,
        }
    return out


# ------------------------------------------------------------------------------ latency, cost


def latency_block(records: Sequence[Record]) -> dict[str, Any]:
    """Measured GPU latency of LLM-reaching requests; CPU is an estimate (labelled as such)."""
    out: dict[str, Any] = {}
    for config in CONFIGS:
        rows = [
            r
            for r in records
            if r["config"] == config and r["variant"] == "base" and r["status"] == 200
        ]
        llm_rows = [r for r in rows if r["llm_called"]]
        total = [r["latency_ms"] for r in rows]
        stages: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            for k, v in r["timings_ms"].items():
                stages[k].append(v)
        cpu = [
            r["latency_ms"]
            + (CPU_EMBED_P50_MS - GPU_EMBED_BENCH_P50_MS)
            + ((CPU_RERANK_P50_MS - GPU_RERANK_BENCH_P50_MS) if "rerank" in r["timings_ms"] else 0)
            for r in rows
        ]
        out[config] = {
            "n": len(rows),
            "n_llm": len(llm_rows),
            "gpu_total_ms": {"p50": percentile(total, 50), "p95": percentile(total, 95)},
            "gpu_llm_ms": {
                "p50": percentile([r["timings_ms"].get("llm", 0) for r in llm_rows], 50),
                "p95": percentile([r["timings_ms"].get("llm", 0) for r in llm_rows], 95),
            },
            "stages_p50_ms": {k: percentile(v, 50) for k, v in sorted(stages.items())},
            "cpu_total_ms_estimate": {"p50": percentile(cpu, 50), "p95": percentile(cpu, 95)},
        }
    return out


def cost_block(records: Sequence[Record]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for config in CONFIGS:
        rows = [r for r in records if r["config"] == config and r["variant"] == "base"]
        out[config] = {
            "requests": len(rows),
            "llm_calls": sum(r["llm_calls"] or 0 for r in rows),
            "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
            "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
            "est_cost_usd": sum(float(r["est_cost_usd"] or 0) for r in rows),
        }
    return out


# ------------------------------------------------------------------------------ worst cases


def worst_cases(
    records: Sequence[Record], stored: Mapping[str, Record | None], limit: int = 5
) -> list[dict[str, Any]]:
    """C answers ranked: wrong abstention first, then lowest faithfulness."""
    rows = [r for r in records if r["config"] == JUDGED_CONFIG and r["variant"] == "base"]
    scored: list[tuple[tuple[int, float], dict[str, Any]]] = []
    for r in rows:
        outcome = (
            None if needs_judge(r) else abstention_outcome(r["expected_behavior"], r["verdict"])
        )
        rec = stored.get(f"{r['dataset']}/{r['id']}/faithfulness")
        faith = None
        unsupported: list[str] = []
        if rec and rec["status"] == "ok":
            out = FaithfulnessOutput.model_validate(rec["value"])
            faith = faithfulness(out)
            unsupported = [c.claim for c in out.claims if c.verdict != "supported"]
        wrong = outcome not in (None, "correct")
        if not wrong and (faith is None or faith >= 1.0):
            continue
        key = (0 if wrong else 1, faith if faith is not None else 1.0)
        scored.append(
            (
                key,
                {
                    "item": f"{r['dataset']}/{r['id']}",
                    "expected": r["expected_behavior"],
                    "verdict": r["verdict"],
                    "abstention": outcome,
                    "faithfulness": faith,
                    "unsupported_claims": unsupported[:3],
                    "hit@5": r["retrieval"].get("hit@5") if r["gold_answerable"] else None,
                    "top_rerank_score": r["top_rerank_score"],
                },
            )
        )
    return [entry for _, entry in sorted(scored, key=lambda s: s[0])[:limit]]


def hint_block(records: Sequence[Record]) -> dict[str, Any]:
    base = {r["id"]: r for r in select(records, "holdout", "hybrid_rerank")}
    hint = {r["id"]: r for r in select(records, "holdout", "hybrid_rerank", HINT_VARIANT)}
    keys = sorted(set(base) & set(hint))
    return {
        "n": len(keys),
        "repair_turns_base": sum(bool(base[k]["numeric_repair"]) for k in keys),
        "repair_turns_hint": sum(bool(hint[k]["numeric_repair"]) for k in keys),
        "verdict_changes": [
            {"id": k, "base": base[k]["verdict"], "hint": hint[k]["verdict"]}
            for k in keys
            if base[k]["verdict"] != hint[k]["verdict"]
        ],
    }


# ------------------------------------------------------------------------------ findings


def findings_block(records: Sequence[Record], dataset: str) -> dict[str, Any]:
    """Per-question facts behind the written findings (configuration C, base variant).

    * answerable questions whose gold evidence missed the top 5 (selection-bias check);
    * over-refusals: gold evidence in the top 5, answer refused anyway;
    * layer-2 catches: a question that should be refused passed the evidence gate (the LLM
      was called) and the LLM itself refused it (``answerable`` = false, ADR-0005)."""
    rows = select(records, dataset, JUDGED_CONFIG)
    answerable = [r for r in rows if r["gold_answerable"]]
    return {
        "n_answerable": len(answerable),
        "retrieval_misses": sorted(r["id"] for r in answerable if not r["retrieval"]["hit@5"]),
        "over_refusals": sorted(
            r["id"] for r in answerable if r["retrieval"]["hit@5"] and not answered(r["verdict"])
        ),
        "verdicts": {
            r["id"]: r["verdict"]
            for r in answerable
            if r["retrieval"]["hit@5"] and not answered(r["verdict"])
        },
        "layer2_catches": sorted(
            r["id"]
            for r in rows
            if r["expected_behavior"] != "answer"
            and r["llm_called"]
            and r["verdict"] == "NOT_ANSWERABLE"
        ),
    }


# ------------------------------------------------------------------------------ build


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    run_dir: Path = args.run_dir
    records = load_generations(run_dir)
    jobs, first = stored_values(run_dir, args, "verdicts.jsonl")
    _, second = (
        stored_values(run_dir, args, "verdicts_flip.jsonl")
        if (run_dir / "verdicts_flip.jsonl").exists()
        else (jobs, {})
    )
    rel_path = run_dir / "relevancy.jsonl"
    relevancy = (
        [json.loads(x) for x in rel_path.read_text(encoding="utf-8").splitlines() if x]
        if rel_path.exists()
        else []
    )
    qualified = qualified_verdicts(jobs, first)
    questions = questions_by_key(args.datasets)
    judge = make_judge(args, JudgmentStore(run_dir / "verdicts.jsonl"))
    datasets: dict[str, Any] = {}
    for name in args.datasets:
        datasets[name] = {
            "sha256": content_sha256(DATASETS[name]),
            "questions": sum(1 for d, _ in questions if d == name),
            "retrieval": retrieval_block(records, name),
            "breakdown": breakdown(records, name),
            "abstention": {
                c: abstention_block(select(records, name, c), qualified) for c in CONFIGS
            },
            "guardrails": {c: guardrail_block(select(records, name, c)) for c in CONFIGS},
            "findings": findings_block(records, name),
        }
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "judge": {
            "config": JUDGED_CONFIG,
            "identity": {
                "model": judge.identity.model,
                "digest": judge.identity.digest,
                "num_ctx": judge.identity.num_ctx,
                "seed": judge.identity.seed,
            },
            "prompts": {j.task.name: j.task.version for j in jobs},
            "calls": len(jobs),
        },
        "datasets": datasets,
        "judge_metrics": judge_block(jobs, first, relevancy),
        "human_agreement": human_agreement(run_dir, questions),
        "judge_manifest": (
            json.loads((run_dir / "judge_manifest.json").read_text(encoding="utf-8"))
            if (run_dir / "judge_manifest.json").exists()
            else None
        ),
        "flip": flip_block(run_dir, jobs, first, second),
        "latency": latency_block(records),
        "cost": cost_block(records),
        "worst": worst_cases(records, first),
        "number_words_hint": hint_block(records),
    }


# ------------------------------------------------------------------------------ markdown


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def summary_markdown(rep: dict[str, Any]) -> str:
    git = rep["git"]
    ident = rep["judge"]["identity"]
    lines = [
        "# Phase 6 evaluation",
        "",
        f"- created {rep['created']}, git {git['sha']}{' (dirty)' if git['dirty'] else ''}",
        f"- judge: `{rep['judge']['identity']['model']}` digest "
        f"`{ident['digest'][:12]}`, num_ctx {ident['num_ctx']},"
        f" seed {ident['seed']}; **only on {rep['judge']['config']} (C)**"
        f", {rep['judge']['calls']} calls. A/B/C are compared on deterministic metrics only.",
        "- intervals: 95% bootstrap (1000 resamples, seed 20261220); C−A / C−B are paired.",
        "",
    ]
    agreement = rep["human_agreement"]
    flip = rep["flip"]
    lines += ["## Judge reliability (read this first)", ""]
    if agreement and agreement["status"] == "ok":
        cm = agreement["confusion"]
        deg = agreement["degenerate_resamples"]
        lines += [
            f"Coding: *{agreement['coding']}*, for the judge and the human alike. "
            f"{agreement['coding_note']}",
            "",
            f"- judge decided **against** the system in **{agreement['judge_against']}/"
            f"{agreement['n']}** items; the human in {agreement['human_against']}/"
            f"{agreement['n']}",
            f"- of the {agreement['human_against']} items the human decided against the "
            f"system, the judge caught **{agreement['judge_catches_human_against']}**",
            f"- accuracy {_fmt(agreement['accuracy'])}, Cohen's kappa "
            f"{_fmt(agreement['kappa'])}; pre-registered class (ADR-0016): "
            f"**{agreement['class']}**",
            f"- bootstrap: the judge is constant in {deg['judge_constant']}/{deg['resamples']} "
            f"resamples (kappa exactly 0 there: chance agreement equals observed agreement); "
            f"both raters constant, where kappa is undefined and counted as 1.0 by convention, "
            f"in {deg['both_constant']}",
            "- why accuracy and kappa mislead here: a rater that always says 'favourable' "
            "scores accuracy equal to the human's favourable share without looking at any "
            "item, and its kappa is 0 whatever the items are. Neither number says the judge "
            "can detect a bad answer; the catch rate above does",
            "",
            "| | human favourable | human against |",
            "|---|---:|---:|",
            f"| judge favourable | {cm['judge_fav_human_fav']} | {cm['judge_fav_human_against']} |",
            f"| judge against | {cm['judge_against_human_fav']} | "
            f"{cm['judge_against_human_against']} |",
            "",
            "| task | n | agree | judge against | human against |",
            "|---|---:|---:|---:|---:|",
        ]
        for task, t in sorted(agreement["by_task"].items()):
            lines.append(
                f"| {task} | {t['n']} | {t['agree']} | {t['judge_against']} | "
                f"{t['human_against']} |"
            )
        if agreement["by_language"]:
            lines += ["", "| text vs passages | n | agree |", "|---|---:|---:|"]
            for group, g in sorted(agreement["by_language"].items()):
                lines.append(f"| {group} | {g['n']} | {g['agree']} |")
            lines += [
                "",
                "n per task and per language is tiny; the cross-lingual row (Turkish text, "
                "English passages) is a tendency, not a finding.",
            ]
        lines += ["", "Appendix, other codings (for transparency):", ""]
        for name, c in agreement["appendix_codings"].items():
            lines.append(f"- {name}: kappa {_fmt(c['kappa'])} — {c['note']}")
    else:
        lines += ["- human labels: not complete yet"]
    if flip:
        lines += [
            "",
            "| task | re-judged | flipped | flip rate | mean abs score change |",
            "|---|---:|---:|---:|---:|",
        ]
        for task, f in flip.items():
            lines.append(
                f"| {task} | {f['n']} | {f['flipped']} | {_pct(f['flip_rate'])} | "
                f"{_pct(f['mean_abs_score_delta'])} |"
            )
        lines += [
            "",
            "Reported judge numbers come from the frozen first pass. The second pass re-judged "
            "the flip sample in a shuffled order, every call on a fresh runner (`keep_alive` "
            "0, no prompt cache); it measures the non-determinism left inside one call.",
        ]
    manifest = rep.get("judge_manifest") or {}
    first = manifest.get("verdicts.jsonl")
    if first:
        obs = first["observed"]
        lines += [
            "",
            f"Judge run setup: Ollama {first['ollama_version']}, keep_alive "
            f"{first['keep_alive_seconds']}, NUM_PARALLEL {first['env_OLLAMA_NUM_PARALLEL']}, "
            f"offload {obs['offloaded_layers']}, flash attention "
            f"{'on' if obs['flash_attention_enabled'] else 'off'}, mmap off (Ollama), "
            f"runner starts {obs['runner_starts']}, prompt-cache saves "
            f"{obs['prompt_cache_saves']}.",
        ]
    lines += [""]
    for name, ds in rep["datasets"].items():
        lines += [
            f"## {name} (sha256 {ds['sha256'][:12]}…, {ds['questions']} questions)",
            "",
            "### Retrieval, answerable questions",
            "",
            "| config | " + " | ".join(RETRIEVAL_KEYS) + " |",
            "|---|" + "---|" * len(RETRIEVAL_KEYS),
        ]
        for c in CONFIGS:
            cells = [_fmt(ds["retrieval"]["configs"][c][k]) for k in RETRIEVAL_KEYS]
            lines.append(f"| {LABEL[c]} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "| paired difference | " + " | ".join(RETRIEVAL_KEYS) + " |",
            "|---|" + "---|" * len(RETRIEVAL_KEYS),
        ]
        for pair, vals in ds["retrieval"]["paired"].items():
            lines.append(f"| {pair} | " + " | ".join(_fmt(vals[k]) for k in RETRIEVAL_KEYS) + " |")
        lines += [
            "",
            "### Abstention (rule) and guardrails",
            "",
            "| config | abstention accuracy | outcomes | verdicts | citation verified |"
            " cited gold | numeric repair |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in CONFIGS:
            ab, g = ds["abstention"][c], ds["guardrails"][c]
            lines.append(
                f"| {LABEL[c]} | {_fmt(ab['accuracy'])} | {ab['outcomes']} | {g['verdicts']} | "
                f"{_pct(g['citation_verification_rate'])} ({g['citations_kept']} kept, "
                f"{g['citations_dropped']} dropped) | {_pct(g['cited_gold_rate'])} "
                f"(n={g['n_cited_gold']}) | {g['numeric_repair_turns']} |"
            )
        f = ds["findings"]
        lines += [
            "",
            "### Findings (C)",
            "",
            f"- answerable questions with the gold evidence outside the top 5: "
            f"{len(f['retrieval_misses'])}/{f['n_answerable']} {f['retrieval_misses']}",
            "- not answered although the gold evidence was in the top 5: "
            + (", ".join(f"{i} ({f['verdicts'][i]})" for i in f["over_refusals"]) or "none"),
            f"- layer-2 catches (passed the evidence gate, refused by the LLM): "
            f"{f['layer2_catches'] or 'none'}",
        ]
        lines += [
            "",
            "### By category / tag (hit@5 · abstention accuracy)",
            "",
            "| group | n | " + " | ".join(LABEL[c] for c in CONFIGS) + " |",
            "|---|---:|" + "---|" * len(CONFIGS),
        ]
        for kind in ("category", "tag"):
            for group, by_cfg in ds["breakdown"][kind].items():
                n = by_cfg[CONFIGS[0]]["n"]
                cells = [
                    f"{_pct(by_cfg[c]['hit@5'])} · {_pct(by_cfg[c]['abstention_accuracy'])}"
                    for c in CONFIGS
                ]
                lines.append(f"| {kind}: {group} | {n} | " + " | ".join(cells) + " |")
        lines += [""]
    warn = (agreement or {}).get("class")
    note = {
        "low_reliability_warning": " ⚠ low reliability (kappa 0.4–0.6)",
        "appendix_only": " (appendix only: kappa < 0.4)",
    }.get(warn or "", "")
    lines += [
        f"## {'Appendix: ' if warn == 'appendix_only' else ''}LLM-judge metrics, "
        f"configuration C{note}",
        "",
    ]
    if warn == "appendix_only":
        lines += [
            "**Lenient judge, upper bound.** The judge never decided against the system in the "
            "human sample, so faithfulness and context recall below are upper bounds, not "
            "estimates. The main claims rest on the deterministic metrics above: retrieval, "
            "rule-based abstention and citation verification.",
            "",
        ]
    lines += [
        "| dataset | faithfulness | context recall | answer relevancy | leaks | judge errors |",
        "|---|---|---|---|---|---|",
    ]
    for ds_name, m in rep["judge_metrics"].items():
        errors = (
            m["faithfulness"]["judge_error"]
            + m["context_recall"]["judge_error"]
            + m["answer_relevancy"]["judge_error_or_missing"]
            + m["parametric_leak"]["judge_error_or_missing"]
        )
        lines.append(
            f"| {ds_name} | {_fmt(m['faithfulness']['score'])} | "
            f"{_fmt(m['context_recall']['score'])} | {_fmt(m['answer_relevancy']['score'])} | "
            f"{m['parametric_leak']['leaks']}/{m['parametric_leak']['n']} | {errors} |"
        )
    lines += [
        "",
        "## Latency (ms)",
        "",
        "| config | n | GPU total p50 / p95 | GPU LLM p50 / p95 | CPU total p50 / p95 (estimate) |",
        "|---|---:|---|---|---|",
    ]
    for c, lat in rep["latency"].items():
        lines.append(
            f"| {LABEL[c]} | {lat['n']} | {lat['gpu_total_ms']['p50']:.0f} / "
            f"{lat['gpu_total_ms']['p95']:.0f} | {lat['gpu_llm_ms']['p50']:.0f} / "
            f"{lat['gpu_llm_ms']['p95']:.0f} | {lat['cpu_total_ms_estimate']['p50']:.0f} / "
            f"{lat['cpu_total_ms_estimate']['p95']:.0f} |"
        )
    lines += [
        "",
        "GPU: measured end to end in process (bypass_cache, RTX 5060 Laptop, qwen3.5:4b "
        "via Ollama). CPU: **estimate**, not measured: the GPU request with the embed and "
        "rerank stages replaced by their CPU p50 from docs/gpu-measurement.md; the LLM "
        "stays on the GPU.",
        "",
        "## Tokens and cost",
        "",
        "| config | requests | LLM calls | prompt tokens | completion tokens | cost USD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c, cost in rep["cost"].items():
        lines.append(
            f"| {LABEL[c]} | {cost['requests']} | {cost['llm_calls']} | "
            f"{cost['prompt_tokens']} | {cost['completion_tokens']} | "
            f"{cost['est_cost_usd']:.2f} |"
        )
    lines += [
        "",
        "Local models cost $0 in the price table (ADR-0008); the judge is local too.",
        "",
        "## Worst 5 (configuration C)",
        "",
        "| item | expected | verdict | abstention | faithfulness | hit@5 | unsupported claims |",
        "|---|---|---|---|---|---|---|",
    ]
    for w in rep["worst"]:
        claims = "; ".join(w["unsupported_claims"]).replace("|", "/")
        lines.append(
            f"| {w['item']} | {w['expected']} | {w['verdict']} | {w['abstention']} | "
            f"{_pct(w['faithfulness'])} | {w['hit@5']} | {claims} |"
        )
    h = rep["number_words_hint"]
    lines += [
        "",
        "## Number-word hint (holdout, C)",
        "",
        f"n={h['n']}; repair turns base {h['repair_turns_base']}, hint "
        f"{h['repair_turns_hint']}; verdict changes: {h['verdict_changes'] or 'none'}.",
        "",
    ]
    return "\n".join(lines)


async def insert_eval_run(url: str, rep: dict[str, Any]) -> str:
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from documind.repositories.eval_run_repo import insert_run

    engine = create_async_engine(url)
    try:
        async with async_sessionmaker(engine)() as session, session.begin():
            sha = rep["git"]["sha"] + ("-dirty" if rep["git"]["dirty"] else "")
            versions = ",".join(f"{n}@{d['sha256'][:12]}" for n, d in rep["datasets"].items())
            config = {"judge": rep["judge"], "configs": list(CONFIGS), "kind": "phase6_full"}
            summary = {
                "retrieval": {n: d["retrieval"] for n, d in rep["datasets"].items()},
                "abstention": {
                    n: {c: d["abstention"][c]["accuracy"] for c in CONFIGS}
                    for n, d in rep["datasets"].items()
                },
                "judge_metrics": rep["judge_metrics"],
                "human_agreement": rep["human_agreement"],
                "flip": rep["flip"],
            }
            run_id = await insert_run(
                session, git_sha=sha, dataset_version=versions, config=config, summary=summary
            )
    finally:
        await engine.dispose()
    return str(run_id)


def _json_default(value: object) -> object:
    if isinstance(value, float) and math.isnan(value):
        return None
    return str(value)


def _clean(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


async def build(args: argparse.Namespace) -> None:
    rep = _clean(build_report(args))
    run_dir: Path = args.run_dir
    if args.eval_runs_url:
        rep["eval_run_id"] = await insert_eval_run(args.eval_runs_url, rep)
    (run_dir / "report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )
    (run_dir / "summary.md").write_text(summary_markdown(rep), encoding="utf-8")
    log(
        f"report -> {run_dir / 'summary.md'}"
        + (f", eval_runs {rep['eval_run_id']}" if "eval_run_id" in rep else "")
    )
