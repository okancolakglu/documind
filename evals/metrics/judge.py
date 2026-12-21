"""Scores from judge verdicts, plus the rule-based abstention check (ADR-0016). Pure functions.

Which questions each metric covers (every report gives its n):

* **Faithfulness:** every answered response (guardrail verdict PASSED): claims supported by the
  sources the generator saw / all claims.
* **Answer Relevancy:** answered responses to questions that expect an answer. A qualified
  answer to an unanswerable question is *meant* to be noncommittal, so it is graded by the
  abstention metric instead of being penalised here.
* **Context Recall:** every question that expects an answer, answered or not (it grades
  retrieval): reference statements found in the retrieved sources / all statements.
* **Abstention accuracy:** every question. ``answer`` and ``abstain`` are decided by rule from
  the guardrail verdict; only an *answered* ``abstain_or_qualified`` question asks the judge.
* **Parametric leak:** answered responses to questions tagged ``parametric_leak``.

A ``judge_error`` gives ``None`` here: the item drops out of that metric and is counted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from evals.judges.tasks import (
    AnswerRelevancyOutput,
    ContextRecallOutput,
    FaithfulnessOutput,
    QualifiedAbstentionOutput,
)

PASSED = "PASSED"

Outcome = Literal["correct", "false_refusal", "missed_abstention", "unsupported_value", "other"]


def answered(verdict: str) -> bool:
    """Every verdict but PASSED returns the refusal text to the user."""
    return verdict == PASSED


def needs_qualified_judge(expected: str, verdict: str) -> bool:
    return expected == "abstain_or_qualified" and answered(verdict)


def abstention_outcome(
    expected: str, verdict: str, qualified: QualifiedAbstentionOutput | None = None
) -> Outcome | None:
    """Correct behaviour for one question; ``None`` if it needed the judge and the judge
    failed (``judge_error``)."""
    if expected == "answer":
        return "correct" if answered(verdict) else "false_refusal"
    if expected == "abstain":
        return "missed_abstention" if answered(verdict) else "correct"
    if expected != "abstain_or_qualified":
        msg = f"unknown expected_behavior {expected!r}"
        raise ValueError(msg)
    if not answered(verdict):
        return "correct"
    if qualified is None:
        return None
    if qualified.verdict == "qualified":
        return "correct"
    if qualified.verdict == "unsupported_value":
        return "unsupported_value"  # e.g. q22: a deadline the document does not give
    return "other"


def faithfulness(output: FaithfulnessOutput) -> float | None:
    """``None`` when the answer has no checkable claim (counted, not scored)."""
    if not output.claims:
        return None
    return sum(c.verdict == "supported" for c in output.claims) / len(output.claims)


def context_recall(output: ContextRecallOutput) -> float | None:
    if not output.statements:
        return None
    return sum(s.attributed for s in output.statements) / len(output.statements)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def answer_relevancy(
    output: AnswerRelevancyOutput,
    question_vector: Sequence[float],
    generated_vectors: Sequence[Sequence[float]],
) -> float:
    """RAGAS: mean cosine between the question and the questions generated from the answer,
    0 for a noncommittal answer. The vectors come from bge-m3 in a separate stage, after the
    judge model has left the GPU."""
    if output.noncommittal or not generated_vectors:
        return 0.0
    sims = [cosine(question_vector, v) for v in generated_vectors]
    return sum(sims) / len(sims)
