# ADR-0008: Observability via query_logs and automated evaluation with a CI gate

- **Status:** Accepted (amended in Phase 3: two-tier retrieval gate, MRR tolerance for 20 answerable questions, setup fingerprint, determinism; amended in Phase 5: background log writer, privacy modes, `/v1/metrics`, price table)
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

## Phase 5 amendments (observability)

1. **One `query_logs` row per request, written in the background.** The orchestrator hands a
   `QueryOutcome` to the sink after the answer is built; the sink builds the row and puts it on a
   **bounded in-process queue** (`QUERY_LOG_QUEUE_SIZE`, default 1 000). One writer task flushes
   every `QUERY_LOG_BATCH_SIZE` rows (50) or `QUERY_LOG_FLUSH_SECONDS` (1 s), whichever comes
   first, in one transaction; if a batch fails (a row whose collection was deleted meanwhile),
   its rows are retried one by one. A full queue **drops** the row and counts it: a slow database
   must never slow down or fail a query. `queued / written / dropped / failed` per process are in
   `/v1/metrics` (`log_writer`). The queue is flushed on shutdown. Cost: a crash loses at most
   one second or one batch of rows; accepted for an observability table.
2. **The response carries the same numbers** (`timings`, `usage`, `est_cost_usd`,
   `cache_status`, `cache_similarity`), so a client does not need the table.
3. **New columns** (migration 0004): every stage as JSON (`timings`) plus columns for the hot
   ones (`input_guard_ms`, `cache_ms` = L1 + L2 lookup, `output_guard_ms`, `llm_repair_ms`),
   `query_language`, `guard_decision`, `answer_fingerprint`, `corpus_version`,
   `cache_similarity`, `numeric_repair_attempted`, the L2 lookup (`semantic_mode`,
   `semantic_would_hit`, `semantic_nearest_similarity`, `semantic_signature_match`,
   `semantic_matched_query`; ADR-0006 shadow mode) and an index on `(collection_id,
   created_at)`.
4. **Privacy: `QUERY_LOG_MODE` = `full` | `hash` | `off`.** `full` stores the question (default,
   for development and evaluation); `hash` stores only HMAC-SHA256(`QUERY_LOG_HASH_KEY`,
   normalised question), which groups equal questions without being reversible by hashing
   candidate questions (a plain SHA-256 of a short question is); `off` stores neither. `hash`
   without a key refuses to start. The L2 matched question follows the same mode.
   **Recommended for production: `hash`.**
5. **Cost** (`observability/cost.py`, `config/llm_prices.yaml`): USD per million input/output
   tokens per provider and model. Local providers (`ollama`, `fake`) cost **0**; a paid model
   that is not in the table gets **NULL** (unknown), never a guessed 0, and `/v1/metrics` counts
   those queries (`unknown_cost_queries`). The table lists only prices that were checked; a
   repair turn adds its own tokens. Cache hits cost 0 (no LLM call).
6. **`GET /v1/metrics?window=15m|1h|6h|24h|7d&collection_id=`** (admin key, ADR-0015): P50 / P95
   / P99 of every stage column, computed in Postgres with `percentile_cont` over the window
   (linear interpolation, numpy's default; NULL timings, i.e. stages that did not run, are
   ignored); exact and semantic hit rates separately, over lookups (MISS + EXACT_HIT +
   SEMANTIC_HIT; BYPASS did not consult the cache); the shadow hit rate and the count of
   neighbours the signature blocked (ADR-0006); refusal rate per verdict; guardrail blocks per
   verdict and input-guard decision; total and average cost, LLM calls. Verified on known data:
   total_ms 1..100 gives P50 50.5, P95 95.05, P99 99.01.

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
- One extra insert per query, batched and off the request path since Phase 5 (rows can be
  dropped under overload or lost on a crash; both are counted or bounded).

## Verification

- Unit tests for metrics (pure functions) with hand-computed examples.
- CI workflow fails when a deliberate retrieval regression is introduced.
- A test asserts that one `query_logs` row is written for each path (hit, abstention, block,
  success).

## Revisit when

The dataset grows (move to versioned `qa_v2`), or traffic justifies a metrics backend.
