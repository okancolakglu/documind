# ADR-0008: Observability via query_logs and automated evaluation with a CI gate

- **Status:** Accepted (amended in Phase 3: two-tier retrieval gate, MRR tolerance for 20 answerable questions, setup fingerprint, determinism)
- **Date:** 2026-12-19
- **Related:** [ADR-0012](0012-reranker-model-and-budget.md), [ADR-0013](0013-evaluation-dataset-and-relevance.md), [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md), [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0006](0006-generational-semantic-cache.md), [architecture.md §6](../architecture.md#6-evaluation)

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

## Phase 3 amendments

1. **Two tiers instead of one.** The production models do not fit a PR budget on a CPU
   runner. The cross-encoder needs about 2.8 s per question (75 s for the set). bge-m3 must
   embed 398 chunks, and the two models are a 2.8 GB download. So:

   | tier | trigger | models | configs | baseline |
   |---|---|---|---|---|
   | **PR gate** | every PR and push to main (`ci.yml`, job `retrieval-gate`) | `paraphrase-multilingual-MiniLM-L12-v2` (pinned), no reranker | A vector, B hybrid | `evals/baselines/retrieval_baseline.minilm.json` |
   | **Nightly** | cron 03:00 UTC + `workflow_dispatch` (`nightly-eval.yml`) | bge-m3 + gte-multilingual-reranker-base 20/512 (ADR-0012) | A, B, C | `evals/baselines/retrieval_baseline.json` |

   The PR tier still runs on **every PR**. It guards everything that is not a model: parser,
   chunker, lexical SQL, fusion and the eval code. Model quality is guarded nightly.
   Measured PR-tier cost in a Linux container (`python:3.12-bookworm-slim` with uv):
   `uv sync --extra ml` took 48 s cold (setup-uv caches it in CI), and the eval took 27 s,
   ingestion included. The model (470 MB) is cached by `actions/cache` under its revision.
   That is about 1.5 min plus runner start-up, well within the 3-minute target.
2. **Gate rule values.** Retrieval metrics are averaged over the **20 answerable** questions,
   not 25. The Hit@5 rule is unchanged: a drop of ≥ 0.04 fails, and one lost question is
   0.05. The MRR rule exists to tolerate a single 1 → 2 slip, which is now 0.5/20 = 0.025, so
   its default becomes **0.025** (was 0.02, derived from n = 25). Hit@1/3, nDCG and Recall
   are printed with their deltas but do not gate. The rules are stored in the baseline file
   and can be overridden with `EVAL_GATE_HIT5_FAIL_DROP` / `EVAL_GATE_MRR_MAX_DROP`
   (`evals/gate.py`).
3. **Setup fingerprint.** A baseline stores the dataset hash, the embedding and reranker
   revisions, and the retrieval, chunking and lexical-match settings. If any of them differs,
   the check fails with "regenerate the baseline". Comparing numbers from different setups
   would be meaningless, and a silent pass would hide the change. Regenerating is an
   explicit, reviewed commit (`python -m evals.gate write`). The dataset hash is taken with
   line endings normalised to LF. A Windows checkout holds CRLF and CI holds LF, and a raw-byte
   hash made the first baselines unusable in CI. That was caught before any push.
4. **Determinism is measured, not assumed.** Chunk-id tie-breaks made two identical runs
   differ (Hit@1 0.50 vs 0.55). They were replaced by stable keys (ADR-0004, amendment 6).
   Two runs with fresh ingestions now give identical per-question results, and the PR-tier
   run is identical on Windows and in a Linux container.
5. **Negative control.** A deliberately broken lexical arm (it returns no rows; the
   fingerprint does not change) fails the PR gate: `REGRESSION hybrid hit@5: 0.750 -> 0.650`,
   exit code 1.
6. **Relevance** is defined in ADR-0013: same document, overlapping pages **and** a fuzzy
   match of the gold evidence text. That replaces "document matches and pages overlap" above.
7. **Deferred:** the `eval_runs` row and the LLM-judge metrics belong to Phase 6. The Phase 3
   runner writes `report.json` and `summary.md` only.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Hosted tracing (LangSmith, Langfuse) only | External dependency and data egress; SQL over our own table answers the questions we need. Can be added later as an exporter. |
| Prometheus/Grafana from day one | More infrastructure than a graduation-scale deployment needs; `query_logs` + SQL covers P95, hit rate and cost. |
| RAGAS as a dependency | Heavy dependency and its own LLM calls; the few metrics we need are small and auditable in-repo. |
| Judge metrics in every PR | Paid, slow and non-deterministic; violates the "no paid API in CI" rule. |
| No ablation | Cannot justify the cost of hybrid search and reranking. |
| Production models in every PR | About 5+ minutes on a CPU runner plus a 2.8 GB model cache. The cross-encoder dominates. The PR tier with a small model guards the code paths; nightly guards model quality. |
| One tolerance for every metric | Fails on harmless ungated movements (Hit@1 from a tie). Two named rules match what a PR should be blocked for. |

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
