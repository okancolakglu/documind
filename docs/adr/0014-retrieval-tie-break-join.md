# ADR-0014: Retrieval queries JOIN `documents` for a stable tie-break

- **Status:** Accepted
- **Date:** 2026-12-20
- **Related:** [ADR-0002](0002-atomic-chunk-swap.md) (amended), [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md) (amendment 6), [ADR-0008](0008-observability-and-evaluation.md), architecture.md §7

## Context

ADR-0004 (amendment 6) requires stable tie-breaks: equal vector distances or equal
`ts_rank_cd` scores must come back in the same order after every re-ingestion, or the
evaluation is not reproducible. Chunk ids are new UUIDs on every ingestion, so they cannot be
the tie-break. Phase 3 therefore sorts ties by `documents.content_sha256`, then
`chunk_index`, which means both search queries JOIN `documents`:

- `vector_search`: the top-k is selected in a subquery on `chunks` alone (the HNSW scan), and
  only the outer query over those k rows joins `documents` by primary key;
- `lexical_search`: the JOIN sits before `ORDER BY ... LIMIT`, so it runs over every matching
  row.

ADR-0002 and architecture.md §7 said the hot path needs "no JOIN with `documents.status`",
because `chunks` only ever holds chunks of READY documents. The JOIN added in Phase 3 does not
filter on status, so the invariant itself still holds. But the documented rule had become "no
JOIN on the hot path", which the code contradicted. This ADR resolves that, based on a
measurement.

## Decision

**Keep the JOIN** (option a). It is a tie-break key lookup by primary key, never a status
filter. The invariant of ADR-0002 is restated precisely: *the retrieval hot path never filters
on `documents.status`; it may join `documents` by primary key for tie-break keys.*

Measured with `scripts/measure_retrieval_join.py`: compose Postgres 17 + pgvector, 100,000
synthetic chunks over 200 documents in one collection (random unit 1024-d embeddings, HNSW
m=16 / ef_construction=64, `ef_search` 100 with `iterative_scan = relaxed_order`, text from a
3,000-word vocabulary), plus a 500-chunk collection next to it; k = 50; `EXPLAIN (ANALYZE,
BUFFERS)`; 30 runs per query, query order shuffled per run:

| collection | query | with JOIN, median (p95) ms | without JOIN, median (p95) ms |
|---|---|---|---|
| 100k chunks | vector | 8.24 (10.52) | 8.27 (10.08) |
| 100k chunks | lexical, 6-term any-match, ~21,500 matching rows | 255.72 (267.00) | 253.61 (265.03) |
| 500 chunks | vector | 1.10 (1.38) | 1.03 (1.31) |
| 500 chunks | lexical | 2.92 (3.15) | 2.82 (3.22) |

The vector plan is `Nested Loop` over the 50 HNSW rows with `pk_documents` lookups of about
0.001 ms each. The difference is within noise. The lexical plan is a `Hash Join` against the
205 document rows. It adds about 2 ms, or 0.8%, on a query whose cost is the `ts_rank_cd`
evaluation and sort of about 21,500 matching rows.

A first run without shuffling showed 8.6 ms against 2.3 ms for the vector query. That gap was
an ordering artefact: the first query of each run read the HNSW pages for the new vector cold.
The script now shuffles the order.

## Alternatives considered

| Alternative | Why not |
|---|---|
| (b) Denormalise a stable key into `chunks` (`document_sha256`, or `chunk_key` = sha256(document hash + chunk index)), written in the atomic swap; migration 0004 | No measurable gain (table above), at the cost of a migration, one more column to keep consistent in the swap, and re-ingesting or backfilling existing chunks |
| (c) Tie-break on `md5(content)` + `chunk_index` | Hashes every matching row on every query (the lexical path has ~21k of them in the benchmark), and identical text in two documents still ties |
| Drop the tie-break | Breaks the reproducibility the evaluation gate depends on (ADR-0008) |

## Consequences

**Positive**

- No migration; the reproducibility tests and the two-run identity of the eval stay as they
  are.
- The rule in the docs now says what the code does.

**Negative / costs**

- The lexical JOIN runs before `LIMIT`, so its cost grows with the number of matching rows.
  It is still a small fraction of the ranking cost.

**Risks and mitigations**

- The benchmark data is synthetic: random vectors and a uniform vocabulary. Real text has a
  skewed term distribution, and its any-match queries can match a larger share of rows. The
  JOIN's share is bounded by the matching row count either way. The phase 5 `query_logs`
  stage timings (ADR-0008) show the real retrieval latency.
- Separate finding, not about the JOIN: the any-match lexical query itself costs about 255 ms
  at 21k matches. If `query_logs` shows lexical retrieval dominating at that scale, the fix
  belongs in the lexical stage (for example a match cap or a `ts_rank` pre-limit). It is not
  a reason to remove this JOIN.

## Verification

- `scripts/measure_retrieval_join.py` reproduces the table above.
- `test_equal_scores_are_ordered_by_document_hash_and_chunk_index_not_by_id` and the
  integration retrieval tests keep the tie-break order pinned.

## Revisit when

- `query_logs` shows the lexical JOIN as a visible share of retrieval latency.
- A collection grows past about 1M chunks.
- The tie-break key changes.
