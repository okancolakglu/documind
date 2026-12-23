"""The part of the frozen evaluation report that the metrics page shows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

type Json = dict[str, Any]

CONFIGS = ("vector", "hybrid", "hybrid_rerank")


def summarize(report: Json) -> Json:
    """Hit@5 and abstention accuracy per dataset, plus how far the LLM judge can be trusted."""
    datasets = {
        name: {
            "hit5": {c: data["retrieval"]["configs"][c]["hit@5"] for c in CONFIGS},
            "abstention": {c: data["abstention"][c]["accuracy"] for c in CONFIGS},
        }
        for name, data in report["datasets"].items()
    }
    human = report["human_agreement"]
    scores = report["judge_metrics"]["all"]
    return {
        "created": report["created"],
        "datasets": datasets,
        "judge": {
            "labelled": human["n"],
            "human_against": human["human_against"],
            "caught": human["judge_catches_human_against"],
            "kappa": human["kappa"]["mean"],
            "scores": {
                k: scores[k]["score"]["mean"]
                for k in ("faithfulness", "context_recall", "answer_relevancy")
            },
        },
    }


def load(results_dir: Path) -> Json | None:
    """None when the report is missing or has another layout: the page then says so."""
    try:
        return summarize(json.loads((results_dir / "report.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        return None
