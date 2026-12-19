# ADR-0005: Three-layer hallucination defense and input/output guardrails

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md), [ADR-0006](0006-generational-semantic-cache.md), [ADR-0007](0007-provider-agnostic-ports.md)

## Context

In enterprise use, a confident wrong answer is worse than "not found". LLMs can answer from
parametric memory, invent citations, or follow instructions hidden in user input or in the
documents themselves (indirect prompt injection). Prompt instructions alone are not enough; the
defense must be **enforced in code** and must be measurable.

## Decision

### Hallucination defense (three layers)

1. **Evidence gate before the LLM.** If the maximum rerank score of the top-5 is below
   `EVIDENCE_THRESHOLD`, return the abstention message
   **"Bu bilgi yüklenen belgelerde bulunmuyor."** (configurable) **without calling the LLM**.
   This also saves cost and latency on out-of-scope questions.

   - **Score scale:** the cross-encoder returns raw logits. The gate compares
     `sigmoid(logit)`, which lies in `[0, 1]`, against the threshold. The value logged as
     `top_rerank_score` is on this sigmoid scale too.
   - **Provisional default:** `EVIDENCE_THRESHOLD = 0.3`. It stays provisional until it is
     calibrated.
   - **Calibration method (Phase 4):** run configuration C (`hybrid_rerank`) over the eval set and
     sweep the threshold from **0.05 to 0.7** in steps of 0.05. For each value, measure
     (a) the **correct-refusal rate** on unanswerable questions and (b) the **false-refusal rate**
     on answerable questions. Pick the value that best balances the two: maximise
     `correct_refusal_rate - false_refusal_rate`, and prefer the lower threshold on ties so that
     fewer answerable questions are refused. Record the sweep table and the chosen value in the
     "Calibration result" section below, then update the default in settings.
   - **Modes without rerank:** in `vector` (A) and `hybrid` (B) mode there is no rerank score.
     There the gate only checks that **at least one candidate** was retrieved. If none was, the
     request abstains. Those modes exist for ablation and are not the production default.
2. **`answerable: bool` in the structured-output schema.** The model must state explicitly whether
   the sources contain the answer; `answerable = false` yields the abstention message.
3. **Citation verification.** The LLM sees sources only as labels `[S1]..[S5]` and returns
   `citations: [{source_id, quote}]`. Each `quote` is searched in the cited chunk's content with
   rapidfuzz `partial_ratio >= 90` (after the same normalisation on both sides). Invalid citations
   are **dropped**. If **no valid citation remains**, the answer is **refused**.

The **document name and page range are added on the server** from the DB, using the verified
chunk ids. The LLM never produces file names or page numbers, so it cannot fabricate them.

Response schema (simplified):

```python
class Citation(BaseModel):
    source_id: Literal["S1", "S2", "S3", "S4", "S5"]
    quote: str


class GeneratedAnswer(BaseModel):
    answerable: bool
    answer: str
    citations: list[Citation]
```

### Guardrails

**Input side** (`input_guard.py`):

- Length limit (`MAX_QUERY_CHARS`).
- Rule-based prompt-injection detection (English and Turkish patterns such as "ignore previous
  instructions", "system prompt", role-play overrides).
- Optional classifier behind a port, disabled by default (no paid calls in tests/CI).
- Scope check based on retrieval score (the evidence gate above).

**Context side** (`prompt_builder.py`): each chunk is wrapped in explicit delimiters, for example
`<source id="S1"> … </source>`, and the system prompt states that everything inside the
delimiters is **data, not instructions**. Delimiter-like sequences inside chunk text are
escaped. This is the indirect-injection defense.

**Output side** (`output_guard.py`, `citation_verifier.py`): schema validation (vendor-native
structured output plus Pydantic validation), `answerable` check, citation verification.

Every request records a `guardrail_verdict` (e.g. `PASSED`, `BLOCKED_INPUT`, `NO_EVIDENCE`,
`NOT_ANSWERABLE`, `CITATION_FAILED`, `SCHEMA_INVALID`) in `query_logs`.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Prompt-only instructions ("answer only from the context") | Not enforceable; models comply most of the time, not always. |
| LLM self-check / second LLM call for faithfulness on every request | Doubles cost and latency; kept for offline evaluation (judge metrics) instead. |
| Exact substring match for quotes | Too strict: whitespace, hyphenation and minor model edits break it. `partial_ratio >= 90` allows small differences but rejects invented quotes. |
| Letting the LLM output file names/pages | Those can be invented; server-side enrichment cannot. |
| Guardrail framework (NeMo Guardrails, Guardrails AI) | Large dependency surface for rules that are a few small, testable functions here. |

## Consequences

**Positive**

- Hallucinated citations are structurally impossible to return; unsupported answers become
  abstentions.
- Out-of-scope questions cost no LLM tokens.
- Every guardrail is a small pure function with unit tests, and its effect is measurable
  (abstention accuracy, faithfulness).

**Negative / costs**

- False abstentions when the threshold is too strict or the model paraphrases instead of quoting;
  the threshold and the prompt are tuned on the eval set.
- Rule-based injection detection is bypassable; it is one layer among several, not a guarantee.

## Verification

- Unit tests: evidence gate boundary (sigmoid scale, and candidate-only check in modes A/B), citation verifier (valid, paraphrased, invented,
  wrong-source quotes), injection patterns, delimiter escaping, abstention when all citations fail.
- Fake LLM provider returns scripted outputs to exercise each branch.
- Eval: abstention accuracy on unanswerable questions, faithfulness judge (ADR-0008).

## Calibration result

_Pending — filled in during Phase 4 (sweep table, chosen `EVIDENCE_THRESHOLD`, dataset version,
reranker model, git SHA)._

## Revisit when

The reranker model changes, which changes the score distribution and requires recalibration. Also
revisit when abstention accuracy or faithfulness in the eval drops, or a cheap local classifier proves better
than the rules.
