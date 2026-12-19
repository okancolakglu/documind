# ADR-0004: Hybrid retrieval with concurrent search, RRF fusion and cross-encoder rerank

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0003](0003-structure-aware-chunking.md), [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0008](0008-observability-and-evaluation.md)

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
5. **Rerank** the 30 candidates with the cross-encoder (`BAAI/bge-reranker-v2-m3`) in a worker
   thread (`asyncio.to_thread`), guarded by an `asyncio.Semaphore(RERANK_CONCURRENCY)` so CPU/GPU
   is not oversubscribed. Keep the **top-5**.
6. Retrieval modes for ablation: `vector` (A), `hybrid` (B, no rerank), `hybrid_rerank` (C,
   default).
7. Lexical search sits behind a **port**, so it can be replaced.

**Honesty note:** `ts_rank_cd` is **not BM25** (no IDF saturation or length normalisation in the
BM25 sense). It is used because it ships with Postgres. The lexical retriever is behind a port and
can be swapped for ParadeDB `pg_search` (real BM25) without touching fusion or callers. Because
RRF uses **only ranks**, the different score scales of cosine and `ts_rank_cd` do not matter.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Vector only | Misses exact-term queries; measured as config A in the ablation. |
| Weighted score sum | Needs score normalisation and tuning per corpus; brittle. RRF is parameter-light and robust. |
| Separate vector DB (Qdrant, Weaviate) / Elasticsearch | Extra infrastructure and a second source of truth; would break the atomic chunk swap (ADR-0002). |
| Running both searches on one session sequentially | Adds latencies instead of overlapping them. |
| Rerank all candidates (100) | Cross-encoder cost grows linearly; top-30 after RRF keeps recall at a fraction of the cost. |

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
