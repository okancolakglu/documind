# ADR-0004: Hybrid retrieval with concurrent search, RRF fusion and cross-encoder rerank

- **Status:** Accepted (amended in Phase 3: lexical any-match, measured HNSW behaviour, anyio primitives, stable tie-breaks, evaluation findings). Items 4–5 (top-30, reranker model) are **superseded by [ADR-0012](0012-reranker-model-and-budget.md)**
- **Date:** 2026-12-19
- **Related:** [ADR-0003](0003-structure-aware-chunking.md), [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0008](0008-observability-and-evaluation.md), [ADR-0012](0012-reranker-model-and-budget.md), [ADR-0013](0013-evaluation-dataset-and-relevance.md)

## Context

Dense retrieval handles paraphrases well but misses exact identifiers (article numbers, product
codes, names). Lexical retrieval is the opposite. Enterprise queries contain both. The two
retrievers produce scores on incompatible scales. A cross-encoder is much more accurate than a
bi-encoder but too slow to run over the whole corpus. Retrieval latency matters on the hot path.

## Decision

1. **Vector search:** top-50 by cosine distance using the pgvector HNSW index
   (`embedding <=> :q`), filtered by `collection_id`. `SET LOCAL hnsw.iterative_scan` (pgvector
   0.8) and `hnsw.ef_search` are set so the filter does not starve results.
2. **Lexical search:** top-50 with `tsv @@ websearch_to_tsquery(:ts_config, :q)` ranked by
   `ts_rank_cd`, using the collection's `ts_config`.
3. The two searches run **concurrently** (`asyncio.TaskGroup`), **each on its own
   `AsyncSession`**, because an `AsyncSession` is not safe for concurrent use.
4. **Fusion in Python with Reciprocal Rank Fusion:**
   `RRF(d) = Σ_i 1 / (k + rank_i(d))`, `k = 60`, rank starting at 1. Keep the **top-30**.
   *Superseded by ADR-0012: keep the top-20.*
5. **Rerank** the 30 candidates with the cross-encoder (`BAAI/bge-reranker-v2-m3`) in a worker
   *(Superseded by ADR-0012: 20 candidates, `Alibaba-NLP/gte-multilingual-reranker-base`,
   `max_length` 512.)*
   thread (`asyncio.to_thread`), guarded by an `asyncio.Semaphore(RERANK_CONCURRENCY)` so CPU/GPU
   is not oversubscribed. Keep the **top-5**.
6. Retrieval modes for ablation: `vector` (A), `hybrid` (B, no rerank), `hybrid_rerank` (C,
   default).
7. Lexical search sits behind a **port**, so it can be replaced.

**Honesty note:** `ts_rank_cd` is **not BM25** (no IDF saturation or length normalisation in the
BM25 sense). It is used because it ships with Postgres. The lexical retriever is behind a port and
can be swapped for ParadeDB `pg_search` (real BM25) without touching fusion or callers. Because
RRF uses **only ranks**, the different score scales of cosine and `ts_rank_cd` do not matter.

## Phase 3 amendments

Measured while implementing the retriever (tests in `tests/integration/test_retrieval.py`):

1. **Lexical any-match.** `websearch_to_tsquery` ANDs every term. A natural-language question
   ("KX-4471 formu nereye verilir") then matches only chunks that contain *every* word,
   including question words such as "nereye". On a question workload the lexical list is
   almost always empty. Lexical search is a recall stage feeding RRF, not a filter, so
   the query is still parsed by `websearch_to_tsquery`, which accepts any user input,
   quotes and `-`, but its top-level `&` operators are relaxed to `|`. Phrases (`<->`) and
   negations (`& !term`) keep their meaning. `ts_rank_cd` still ranks chunks that cover
   more terms higher. Setting: `LEXICAL_MATCH=any|all` (default `any`), so the eval can compare
   both. A query that yields no lexemes (only stop words or punctuation) returns no rows
   (`numnode(q) = 0`) instead of raising an error or doing a full scan.
2. **`hnsw.iterative_scan` default differs by version:** `off` in pgvector 0.8 and
   `strict_order` in 1.0.0 (measured on `pgvector/pgvector:pg17`). It is set explicitly to
   `relaxed_order` with `set_config(..., is_local => true)`, so behaviour does not depend on
   the server version and nothing leaks to the next transaction on a pooled connection.
   `relaxed_order` scans less than `strict_order`, and an outer query re-sorts by distance.
   `HNSW_EF_SEARCH` (default 100) must be at least `VECTOR_TOP_K`. Startup validates this.
3. **Planner choice for small collections.** For a selective `collection_id` filter Postgres
   uses the `ix_chunks_collection` btree plus an exact sort instead of HNSW. That is the better
   plan there, with exact results. Iterative scan matters for large collections. The test
   forces the HNSW path and shows `iterative_scan=off` returns fewer than k rows where
   `relaxed_order` returns k.
4. **Concurrency primitives.** The implementation uses anyio, as the worker does:
   `create_task_group` instead of `asyncio.TaskGroup`, `CapacityLimiter(RERANK_CONCURRENCY)`
   instead of `asyncio.Semaphore`, and `anyio.to_thread.run_sync` instead of
   `asyncio.to_thread`. The semantics are the same. When one search fails, the other is
   cancelled and `except*` re-raises the original exception, not an `ExceptionGroup`.
5. **Scores.** The reranker port returns raw logits. The retriever applies one numerically
   stable sigmoid, so the evidence gate (ADR-0005) always sees [0, 1]. `/v1/search` exposes
   every stage (vector, lexical, fused with per-list ranks, final) and the stage timings. It
   is not registered when `ENVIRONMENT=prod`.

6. **Stable tie-breaks.** Chunk ids are new UUIDs on every ingestion. Ordering ties by id made
   two ingestions of the same files return different lexical lists (`ts_rank_cd` ties are
   frequent) and different RRF orders. Measured: Hit@1 of config B moved 0.50 ↔ 0.55 between
   two identical runs. Ties are now broken by stable keys:
   - lexical and vector: `documents.content_sha256`, then `chunk_index`;
   - RRF: the better single rank, then the list it comes from (vector before lexical).
   
   Verified: two runs with fresh ingestions give identical per-question results, and the
   MiniLM run is identical on Windows and in a Linux container. This is what makes the
   deterministic CI gate (ADR-0008) possible.

## Evaluation findings (qa_v1, 20 answerable questions; ADR-0013)

Nightly baseline (bge-m3, gte reranker 20/512), report `20261219T231235Z`:

| config | Hit@1 | Hit@5 | MRR@10 | coverage nDCG@5 | Recall@5 | p50 latency |
|---|---|---|---|---|---|---|
| A vector | 0.700 | 0.900 | 0.815 | 0.795 | 0.850 | 50 ms |
| B hybrid (no rerank) | 0.550 | 0.850 | 0.705 | 0.730 | 0.825 | 51 ms |
| C hybrid_rerank | 0.800 | 1.000 | 0.879 | 0.893 | 0.975 | 2.8 s |

- **Unreranked hybrid is worse than vector alone** on this corpus with bge-m3. The any-match
  lexical list (non-empty for 96% of questions) is noisy, and plain RRF weighs it equally
  with a strong dense retriever. Its value shows up as *candidate recall*: the fused top-20
  contains every gold requirement (recall 1.0). The reranker then turns those candidates into
  the best ranking (C). B is a measurement point, not a production mode. With a weak embedding
  the picture reverses: on the PR-gate MiniLM run, B beats A (Hit@5 0.75 vs 0.65), because
  lexical recovers what the embedding misses.
- **`LEXICAL_MATCH` stays `any`.** The production mode is C, and there any vs all differ only
  at noise level (MRR 0.822 vs 0.826, Hit@5 equal, bge-v2-m3 run `20261219T215401Z`). `all`
  leaves the lexical list empty for 92% of the questions, so it would silently disable the
  lexical arm. Its purpose, matching codes and article numbers ("GV.SC", "Madde 34") that the
  embedding blurs, only works with `any`.
- **Weighted RRF experiment (lexical weight 0.5, B and C only).** This is exploratory and the
  **default is unchanged**. Tuning the weight on the questions that score it would overfit.

  | variant | config | Hit@1 | Hit@5 | MRR@10 | coverage nDCG@5 | Recall@5 |
  |---|---|---|---|---|---|---|
  | weight 1 (plain RRF) | B hybrid | 0.550 | 0.850 | 0.705 | 0.730 | 0.825 |
  | weight 0.5 | B hybrid | 0.600 | 0.850 | 0.747 | 0.751 | 0.825 |
  | weight 1 (plain RRF) | C hybrid_rerank | 0.800 | 1.000 | 0.879 | 0.893 | 0.975 |
  | weight 0.5 | C hybrid_rerank | 0.800 | 1.000 | 0.879 | 0.893 | 0.975 |

  Down-weighting lexical helps B a little (+1 question at Hit@1, MRR +0.04) but stays below
  vector alone. C is identical, because the fused top-20 holds the same relevant chunks either
  way. Revisit with a held-out question set (Phase 6) before changing anything.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Vector only | Misses exact-term queries; measured as config A in the ablation. |
| Weighted score sum | Needs score normalisation and tuning per corpus; brittle. RRF is parameter-light and robust. |
| Separate vector DB (Qdrant, Weaviate) / Elasticsearch | Extra infrastructure and a second source of truth; would break the atomic chunk swap (ADR-0002). |
| Running both searches on one session sequentially | Adds latencies instead of overlapping them. |
| Lexical AND (`websearch_to_tsquery` as is) | Natural-language questions rarely contain only words present in one chunk; the lexical list is empty for most questions. Kept as `LEXICAL_MATCH=all` for measurement. |
| `plainto_tsquery` / hand-built OR query | `plainto_tsquery` also ANDs; a hand-built query loses quoting and negation and must escape tsquery syntax itself. |
| Rerank all candidates (100) | Cross-encoder cost grows linearly; top-20 after RRF keeps the full candidate recall (1.0 on qa_v1) at a fraction of the cost (ADR-0012). |
| Weighted RRF (lexical 0.5) as default | Small gain only for unreranked B, none for C; chosen on the same questions it is scored on (overfitting). Kept as an eval experiment (`--lexical-weights`). |
| Tie-break by chunk id | Ids change on re-ingestion, so results were not reproducible (see amendment 6). |

## Consequences

**Positive**

- Hybrid recall with a single datastore and transactional consistency.
- Latency ≈ max(vector, lexical) + fusion + rerank, not the sum.
- Rerank scores give a calibrated-enough signal for the evidence gate (ADR-0005).

**Negative / costs**

- Two DB connections per query; the pool must be sized for it.
- The cross-encoder is the dominant latency on CPU; the semaphore turns overload into queueing
  instead of thrashing.
- `ts_rank_cd` is weaker than BM25 (documented above).

## Verification

- Unit tests for RRF (pure function): ranks, ties, documents present in only one list, `k`.
- Integration tests: both searches respect `collection_id`; concurrent sessions work.
- Ablation A/B/C metrics in the eval report; CI gate on retrieval metrics (ADR-0008).

## Revisit when

The eval shows lexical recall is the bottleneck (switch to `pg_search`), or corpus size makes
HNSW filtered search too slow (consider partitioning by collection).
