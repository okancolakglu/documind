# ADR-0002: Atomic chunk swap with embeddings computed outside the transaction

- **Status:** Accepted (amended in Phase 2: lock order, fencing, stale-content guard; amended by ADR-0014: tie-break JOIN)
- **Date:** 2026-12-19
- **Related:** [ADR-0001](0001-postgres-ingestion-queue.md), [ADR-0006](0006-generational-semantic-cache.md)

## Context

Embedding a document takes a long time (model inference over hundreds of chunks). If that work
happens inside an open transaction, locks are held and connections are tied up for seconds or
minutes, and readers may see a half-indexed document. Queries must never return chunks from a
partially processed document, and the cache must know exactly when the corpus changed.

## Decision

1. Parse, chunk and **embed outside any database transaction**. The worker keeps the results in
   memory.
2. Then, in **one short transaction**, in this order:
   - `SELECT … FROM documents WHERE id = :doc FOR UPDATE`. The document row is always locked
     first (also by DELETE and by an upload of a new version), so these never deadlock. If the
     document was deleted meanwhile, there is nothing to do.
   - **Fence the job:** `UPDATE ingestion_jobs SET status = 'SUCCEEDED' WHERE id = :job AND
     locked_by = :me AND status = 'RUNNING'`. Zero rows means this worker lost its lease
     (ADR-0001), so it raises `LeaseLostError` and rolls back.
   - **Stale-content guard:** if `documents.content_sha256` no longer equals the hash that was
     processed, a newer version was uploaded during processing. That version's own job will
     index it, so this result is discarded (the job is still `SUCCEEDED`, as "superseded").
   - `DELETE FROM chunks WHERE document_id = :doc`
   - bulk `INSERT` of the new chunks (with `collection_id` and `ts_config` copied from the
     collection, and the application-folded `search_section` / `search_text`, ADR-0011)
   - update the document: `status = 'READY'`, `version = version + 1`, `chunk_count`,
     `page_count`, `processed_at = now()`, `error_message = NULL`
   - `UPDATE collections SET corpus_version = corpus_version + 1 WHERE id = :coll`
3. Deleting a document also bumps `corpus_version` in the same transaction (chunks go away through
   `ON DELETE CASCADE`).

**Invariant:** the `chunks` table contains only chunks of `READY` documents, and every READY
document's chunk set is complete. Therefore the retrieval hot path filters only on
`collection_id` and needs **no JOIN with `documents.status`**.

> **Amended by [ADR-0014](0014-retrieval-tie-break-join.md):** the hot path never *filters* on
> `documents.status`, but it does join `documents` by primary key for the stable tie-break key
> `content_sha256` (ADR-0004, amendment 6). Measured cost at 100k chunks: none for the vector
> query, about 2 ms (0.8%) for the lexical query.

Re-indexing an already READY document (e.g. after an embedding model change) keeps the document
`READY` and serves its old chunks until the swap; progress is tracked on the job row. The swap
replaces them atomically.

Because `status` alone cannot show re-processing, `GET /v1/documents/{id}` includes
**`latest_job`**: the most recent `ingestion_jobs` row for the document (highest `id`) with
`id`, `status`, `attempts`, `max_attempts`, `run_after`, `last_error`, `created_at`. It is `null`
only if no job exists. The UI shows a re-processing state when `status = READY` and
`latest_job.status` is `QUEUED` or `RUNNING`, and a failed re-index when it is `FAILED`. The
document itself stays READY with its previous chunks. See the example in
[architecture.md §4](../architecture.md#4-ingestion).

## Alternatives considered

| Alternative | Why not |
|---|---|
| Embed inside the transaction | Long-held locks and connections, pool exhaustion, readers blocked or seeing partial data. |
| Insert chunks incrementally, filter by `documents.status` at query time | Every query pays a JOIN; partial state is visible to any query that forgets the filter. |
| Shadow table + rename | More complex for no gain at per-document granularity. |

## Consequences

**Positive**

- Readers see either the old complete chunk set or the new one, never a mix.
- Transactions are short (milliseconds to low seconds); the connection pool stays healthy.
- `corpus_version` gives the cache an exact, monotonic invalidation signal (ADR-0006).
- The swap is idempotent, which makes at-least-once job execution safe (ADR-0001).

**Negative / costs**

- Embeddings for one document are held in memory before the write (bounded by document size;
  very large documents may need batching into a staging table later).
- Every corpus change invalidates the whole collection's cache generation, even for queries
  unrelated to the changed document. This is accepted for correctness (see ADR-0006).

## Verification

Integration tests (`tests/integration/test_ingestion_pipeline.py`):

- Re-upload: until the swap the document stays `READY` with its old chunk ids; after it, all
  chunks are new, `documents.version = 2`, `corpus_version` +1, and the old blob is deleted.
- Fault injection: an extra chunk with `page_start = 0` violates `ck_chunks_page_range` *after*
  the old chunks were deleted in the same transaction. Afterwards the old chunks (ids and
  content), `version`, `status` and `corpus_version` are unchanged, and the fenced job update
  was rolled back too, so the job is still `RUNNING` for this worker to retry.
- Stale content: a new version uploaded while the old one is being embedded is not overwritten
  by the old result.
- DELETE: chunks and jobs cascade, `corpus_version` +1 in the same transaction, the blob is
  removed after commit.
- Concurrent reads during a swap are checked in Phase 3, when the retrieval queries exist.

## Revisit when

Documents become large enough that in-memory buffering of embeddings is a problem.
