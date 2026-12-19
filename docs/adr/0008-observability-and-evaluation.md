# ADR-0008: Observability via query_logs and automated evaluation with a CI gate

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md), [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0006](0006-generational-semantic-cache.md), [architecture.md §6](../architecture.md#6-evaluation)

## Context

Claims such as "hybrid + rerank is better" or "the cache saves cost" must be backed by numbers.
Quality regressions in RAG are silent: code still runs while answers get worse. We need
per-request latency/cost visibility and a reproducible quality measurement that blocks
regressions without paid API calls in CI.

## Decision

### Observability

- **structlog** JSON logs; a middleware assigns a `request_id` (or accepts `X-Request-ID`), binds
  it to the log context, and returns it in the response.
- `observability/stopwatch.py` measures stages; `observability/cost.py` estimates cost from token
  counts and a per-model price table (configurable; values are estimates).
- For every query, one `query_logs` row stores: stage timings (`embed_ms`, `vector_ms`,
  `lexical_ms`, `fusion_ms`, `rerank_ms`, `llm_ms`, `total_ms`), `llm_model`, prompt/completion
  tokens, `est_cost_usd`, `top_rerank_score`, `retrieved_chunk_ids`, `cache_status`,
  `guardrail_verdict`, `answerable`, `retrieval_mode`.
- P95 latency and cache hit rate are computed in SQL with `percentile_cont` (example in
  architecture.md §7.3). `BRIN(created_at)` keeps time-range queries cheap on an append-only table.

### Evaluation

- Dataset `evals/datasets/qa_v1.jsonl`: **25 questions**, **~5 unanswerable**, each labelled
  with gold document(s) and page(s); corpus in `evals/datasets/corpus/`.
- **Ablation:** **A** `vector`, **B** `hybrid`, **C** `hybrid_rerank`.
- **Deterministic retrieval metrics** — Hit@k, MRR, nDCG@k. A retrieved chunk is relevant if its
  document matches a gold document and its page range overlaps the gold pages. These run on
  **every PR in CI** against `evals/baselines/retrieval_baseline.json`. Updating the baseline is
  an explicit, reviewed commit.
- **Gate rule:** the build **fails** if, compared with the baseline,
  - **Hit@5 drops by >= 0.04**, or
  - **MRR drops by > 0.02**.

  The gate is **deterministic**: fixed corpus, deterministic chunking, local embedding/reranker
  models, no LLM. The same commit always yields the same metrics. The tolerance therefore does
  **not** absorb run-to-run noise. It exists because the **dataset is small**: with 25 questions
  one question moves Hit@5 by 1/25 = 0.04, so the Hit@5 rule fails on **any single lost
  question**. MRR moves in finer steps, because a gold chunk that slips from rank 1 to rank 2
  costs 0.5/25 = 0.02. The MRR rule tolerates that one-step slip and fails on anything larger.
  Comparisons use a small epsilon (1e-9) so that floating-point error in `1/25` cannot flip the
  result. Both tolerances are configurable (`EVAL_GATE_HIT5_FAIL_DROP`,
  `EVAL_GATE_MRR_MAX_DROP`). Retrieval metrics are computed over the answerable questions only.
  With ~20 of them, one question moves Hit@5 by 0.05, which is still >= 0.04, so the rule keeps
  its meaning.
- **LLM-judge metrics** — Faithfulness, Context Recall, Answer Relevancy — plus **abstention
  accuracy** on unanswerable questions run **nightly or manually** (they need a paid API). The
  judge model differs from the generator model. Judge prompts are versioned in
  `evals/judges/prompts/`.
- `evals/runner.py` writes `report.json` + `summary.md` to `evals/reports/` (gitignored) and
  inserts an `eval_runs` row (`git_sha`, `dataset_version`, `config`, `summary`).

## Alternatives considered

| Alternative | Why not |
|---|---|
| Hosted tracing (LangSmith, Langfuse) only | External dependency and data egress; SQL over our own table answers the questions we need. Can be added later as an exporter. |
| Prometheus/Grafana from day one | More infrastructure than a graduation-scale deployment needs; `query_logs` + SQL covers P95, hit rate and cost. |
| RAGAS as a dependency | Heavy dependency and its own LLM calls; the few metrics we need are small and auditable in-repo. |
| Judge metrics in every PR | Paid, slow and non-deterministic; violates the "no paid API in CI" rule. |
| No ablation | Cannot justify the cost of hybrid search and reranking. |

## Consequences

**Positive**

- Every architectural claim (hybrid, rerank, cache, evidence gate) is backed by a number.
- Retrieval regressions are blocked before merge, deterministically and without cost.
- Per-request cost and latency are queryable for the demo and for interviews.

**Negative / costs**

- A 25-question set is small. Metrics are indicative, not definitive, and the gate is coarse:
  one question is the smallest unit it can detect.
- CI needs the embedding/reranker models (download + cache) and a Postgres service, which makes the
  pipeline slower.
- One extra insert per query (can be made asynchronous/batched if it shows up in latency).

## Verification

- Unit tests for metrics (pure functions) with hand-computed examples.
- CI workflow fails when a deliberate retrieval regression is introduced.
- A test asserts that one `query_logs` row is written for each path (hit, abstention, block,
  success).

## Revisit when

The dataset grows (move to versioned `qa_v2`), or traffic justifies a metrics backend.
