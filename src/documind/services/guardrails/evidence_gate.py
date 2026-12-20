"""Evidence gate (ADR-0005, layer 1): refuse before the LLM when retrieval found nothing usable.

Two behaviours, depending on the retrieval mode:

* ``hybrid_rerank`` (production): the best rerank score of the final results, a sigmoid
  probability in [0, 1], must reach ``EVIDENCE_THRESHOLD``. Off-topic questions score low and are
  answered with the not-found message **without an LLM call**, which also saves its cost.
* ``vector`` / ``hybrid`` (ablation arms A and B): there is no rerank score. Cosine and RRF
  scores are not calibrated probabilities, so no threshold is applied; the gate only checks that
  at least one candidate was retrieved. These modes therefore send off-topic questions to the
  LLM, and only the ``answerable`` flag and citation verification stop them.

The gate is a relevance check, not an answer check. A question whose *topic* is in the documents
but whose detail is not (qa_v1 q22, q23) scores high and passes; the later layers catch it.

The threshold is calibrated per reranker model and revision. ``calibration_warning`` reports a
mismatch at startup, because another model's scores live on another scale (ADR-0012).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from documind.domain.entities import RetrievalMode
from documind.services.retrieval.hybrid import RankedChunk


@dataclass(frozen=True, slots=True)
class GateResult:
    passed: bool
    top_score: float | None  # sigmoid rerank score; None without a reranker
    reason: str  # "ok" | "below_threshold" | "no_candidates"


def evaluate_evidence(
    results: Sequence[RankedChunk], mode: RetrievalMode, threshold: float
) -> GateResult:
    if not results:
        return GateResult(passed=False, top_score=None, reason="no_candidates")
    if mode is not RetrievalMode.HYBRID_RERANK:
        return GateResult(passed=True, top_score=None, reason="ok")
    scores = [r.rerank_score for r in results if r.rerank_score is not None]
    top = max(scores) if scores else None
    if top is None or top < threshold:
        return GateResult(passed=False, top_score=top, reason="below_threshold")
    return GateResult(passed=True, top_score=top, reason="ok")


def calibration_warning(
    *, reranker_identity: str, calibrated_for: str, uses_real_reranker: bool
) -> str | None:
    """A warning text when the threshold was calibrated for another reranker, else ``None``."""
    if not uses_real_reranker or reranker_identity == calibrated_for:
        return None
    return (
        f"EVIDENCE_THRESHOLD was calibrated for {calibrated_for} but the reranker is "
        f"{reranker_identity}; rerank scores are model-specific, so recalibrate the threshold "
        "(evals/tools/calibrate_gate.py) and set EVIDENCE_THRESHOLD_CALIBRATED_FOR"
    )
