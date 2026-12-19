# ADR-0006: Two-level cache with generational invalidation

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0002](0002-atomic-chunk-swap.md), [ADR-0005](0005-hallucination-defense-and-guardrails.md), [architecture.md §8](../architecture.md#8-redis)

## Context

Many enterprise questions repeat, exactly or as paraphrases. A full RAG call (embed, two
searches, rerank, LLM) is the slowest and most expensive path. A cache that serves an answer based
on an **outdated corpus** is a correctness bug. Invalidation must also be correct when a document
is **added**: a new document can change the answer to a question whose cached answer cited none of
it.

## Decision

**L1 exact cache:** key `cache:exact:{coll}:{corpus_ver}:{prompt_ver}:{sha256(norm_query)}`,
value = answer JSON, TTL 24 h. Normalisation: Unicode NFKC, Turkish-aware casefolding, whitespace
collapse, trimmed trailing punctuation.

**L2 semantic cache:** `cache:sem:{uuid}` HASH with `collection`, `corpus_ver`, `prompt_ver`,
`query`, `embedding` (FLOAT32), `answer_json`, `created_at`, TTL 24 h; indexed by
`idx:semcache` (TAG fields + HNSW COSINE vector). Lookup is KNN 1 **pre-filtered by the three
tags**; a hit requires **cosine similarity >= 0.95** **and** the same numbers and dates in both
queries (extracted from `query` and compared as sets). "2023 leave days" must not hit
"2024 leave days".

**Generational invalidation:** `collection`, `corpus_version` and `prompt_version` are part of
every key and tag. When a chunk swap or a delete bumps `corpus_version` (ADR-0002), or a prompt
change bumps `prompt_version`, old entries simply **stop matching** and expire by TTL. Nothing is
deleted explicitly.

- **Source of truth for `corpus_version` is Postgres**, read at the start of each query (PK
  lookup). Redis is never trusted for it.
- The query embedding is computed **once** after an L1 miss and reused for L2 and vector search.
- **Only answers that passed the guardrails with verified citations are cached.** Abstentions and
  refusals are not cached.
- Cache status (`MISS`, `EXACT_HIT`, `SEMANTIC_HIT`, `BYPASS`) is logged per request.
- Redis being down degrades to `BYPASS`; it never fails the request.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Delete cache entries of the documents an answer cited | Wrong when a document is **added**: the old answer cited nothing from the new document but may now be incomplete or wrong. Also requires reverse indexes and races with concurrent writes. |
| Short TTL only | Serves stale answers until the TTL expires, and a short TTL lowers the hit rate. |
| No semantic cache | Paraphrases miss; most repeated enterprise questions are paraphrases. |
| Lower similarity threshold (0.90) | More hits but more wrong hits; 0.95 plus number/date matching favours correctness. |

## Consequences

**Positive**

- Invalidation is correct by construction, O(1), and race-free (a new generation is visible as
  soon as the swap commits).
- Hits skip retrieval and the LLM entirely: large latency and cost savings.
- No cache-write path can store an unverified answer.

**Negative / costs**

- Any corpus change invalidates the whole collection's cache, including unrelated questions;
  accepted for correctness.
- Orphaned entries occupy memory until TTL expiry; bounded by TTL and Redis `maxmemory` policy.
- One extra Postgres read per query for `corpus_version`.

## Verification

- Unit tests: normalisation, key format, number/date signature comparison, "only verified answers
  are written".
- Integration tests (Redis testcontainer): exact hit, semantic hit above threshold, miss below
  threshold, miss after `corpus_version` bump, miss when numbers differ, BYPASS when Redis is down.
- Metrics: hit rate by type from `query_logs`.

## Revisit when

Collections become large and change often enough that whole-collection invalidation makes the
hit rate too low.
