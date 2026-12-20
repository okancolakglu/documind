# ADR-0006: Two-level cache with generational invalidation

- **Status:** Accepted (2026-12-19); amended 2026-12-20 by the Phase 5 implementation and
  measurements below (answer fingerprint, language, L2 in shadow mode)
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

## Implementation (Phase 5)

The decision above holds; the measured implementation refines the scope and the L2 rules.

**Scope of an entry.** Every L1 key and every L2 tag carries the collection, `corpus_version`,
an **answer fingerprint**, the retrieval mode and the **question language**:

- L1: `cache:exact:{coll}:{cv}:{fp}:{mode}:{lang}:{sha256(cache_normalize(q))}`.
- L2 TAG fields: `coll cv fp mode lang` (+ `sig`, kept for inspection).
- `fp` = sha256 (16 hex) over the LLM provider/model, the reranker identity (model@revision),
  the embedding provider/model@revision and `PROMPT_VERSION` (`services/cache/scope.py`). A model
  or prompt change makes every cached answer unreachable without a delete, exactly like a corpus
  change. `prompt_ver` of the original key is one part of `fp`.
- `lang` (`domain/language.py`: `tr` | `en` | `und`, a deterministic heuristic, 25/25 qa_v1 and
  26/26 injection_v1 rows correct): an English question must not be answered with a Turkish
  answer, however close the multilingual embeddings are (cross-lingual pairs reach cosine 0.97).
  The language also selects the normalisation (Turkish I/ı folding only for `tr`).

**L2 lookup.** `KNN 5` pre-filtered by the scope tags, `SORTBY dist`, `DIALECT 2`. The hit is the
nearest result that has (1) cosine similarity >= `CACHE_SIMILARITY_THRESHOLD` and (2) the same
**signature** as the question; the signature is compared on the stored `sig_text`, not filtered
on its tag, so the lookup also reports the nearest neighbour the signature rejected.

- Signature (`domain/cache_keys.py`, `cache_signature`): numbers (digits and Turkish/English
  number words, the strict parser of the numeric guard) and month names, always. Behind flags,
  default off: `CACHE_NEGATION_SIGNATURE` (count of negation markers: Turkish `-mA-` verb forms,
  `değil`, `yok`; English `not`, `n't`, `no`, `never`, `without`, ...) and
  `CACHE_DIRECTION_SIGNATURE` (classes `max` / `min` / `before` / `after`: "en az" = "asgari" =
  "minimum").
- Writes: `HSET` + `EXPIRE` in one `MULTI/EXEC` (a hash without a TTL would never be evicted
  under `volatile-lru`). Only `PASSED` answers with verified citations are written, never with
  `bypass_cache`.
- A Redis error never fails a query: it is logged once per outage, Redis is skipped for
  `REDIS_RETRY_AFTER_SECONDS` (circuit), and the lookup counts as a miss. A **refused** index
  (Redis answered with an error) is a configuration problem, not an outage: L2 is disabled for the
  process and the circuit stays closed, so L1 and the rate limiter keep using Redis. Measured: the
  Query Engine creates indexes on **database 0 only** ("Cannot create index on db != 0"); the ML
  compose stack used `/1` and had L2 silently off. `REDIS_URL` must name database 0.

**`CACHE_SEMANTIC_MODE` = `off` | `shadow` | `on`, default `shadow`.** `off`: no L2 lookup or
write. `shadow`: L2 is written and looked up, the result goes to `query_logs`
(`semantic_would_hit`, `semantic_nearest_similarity`, `semantic_signature_match`,
`semantic_matched_query`; the matched question follows `QUERY_LOG_MODE` like the question itself)
and `/v1/metrics` reports `shadow_hit_rate` and `signature_blocked`, but the answer is **never
served** from L2. `on`: hits are served (`SEMANTIC_HIT`). L1 is on in every mode.

## Calibration: why L2 ships in shadow mode

bge-m3 at the pinned revision on CPU, `evals.tools.calibrate_cache`; reports under
`evals/reports/cache-calibration*/` (gitignored, regenerated by the tool).

**Finding: a pure similarity threshold is unsafe for Turkish.** Turkish negation is a verb suffix:
"Açık rıza olmadan kişisel veri işlenebilir mi?" and "... işlenemez mi?" differ by two letters and
have cosine 0.99. Antonyms of direction ("en az" / "en çok") reach 0.97-0.98. Paraphrases spread
far lower (min 0.74-0.80). No threshold separates the two populations.

*cache_pairs_v1* (75 hand-written pairs, in-sample; paraphrases are the qa_v1 questions):

| rules | highest passing negative | lowest zero-false-hit threshold | paraphrase hit rate there |
|---|---:|---:|---:|
| numbers + language (production) | 0.9905 (negation) | 0.995 | **0 %** |
| + negation | 0.9734 | 0.98 | 15.6 % |
| + negation + direction | 0.8194 | 0.90 | 78 % |

At the only threshold where the production rules make no false hit (0.995), **no paraphrase
hits**: L2 would cost a lookup and save nothing. The signature flags look decisive in-sample, but
they were designed while looking at these pairs.

*cache_pairs_holdout_v1* (40 pairs written independently of v1 and its results, same categories,
committed before the measurement: commit `19143b4`):

| threshold | signatures off: paraphrase hits | false hits | + negation: hits | false hits | + negation + direction: hits | false hits |
|---:|---:|---:|---:|---:|---:|---:|
| 0.90 | 4/16 (25 %) | 8/24 | 4/16 | 2/24 | 4/16 | 1/24 |
| 0.95 | 3/16 (18.8 %) | 6/24 | 3/16 | 2/24 | 3/16 | 1/24 |
| 0.98 | 1/16 (6.2 %) | 1/24 | 1/16 | 0/24 | 1/16 | 0/24 |

- Out of sample the flags still remove most false hits (8 → 1 at 0.90), but not all: the
  remaining one is a role antonym ("işverenin" / "işçinin haklı nedenle fesih hakkı", 0.965)
  that no lexical signature covers.
- The paraphrase hit rate is much lower than in-sample (median cosine 0.875 vs 0.954): the
  holdout paraphrases are rephrased more freely, which is closer to real users. Even at 0.90 only
  a quarter of the paraphrases would be served.
- The negation rule also blocks a real paraphrase ("... kaç saati geçemez?" / "... üst sınırı kaç
  saattir?"): it costs misses, never wrong answers.

**The only zero-false-hit setting on the holdout set (0.98 with both signatures) serves 1 of 16
paraphrases.** Word-level signatures cannot catch role swaps ("işverenin" / "işçinin haklı
nedenle fesih hakkı", cosine 0.965): the question has the same numbers, negations and directions,
only who acts changes. A safe L2 therefore needs a **pair check by a cross-encoder** (the cached
question against the new one) before a hit is served. That is future work; until it exists, L2
stays in shadow mode.

**Decision.** L2 is deployed in **shadow mode** (default `CACHE_SEMANTIC_MODE=shadow`), threshold
0.95, both signature flags off. Shadow mode collects the would-be hits of real traffic without
any risk to answers. Turning L2 on is a separate decision, to be taken on (1) the holdout table
above and (2) shadow data: a sample of `semantic_would_hit` rows reviewed by hand for false hits,
together with `shadow_hit_rate` (is L2 worth it?). Expected outcome on this data: `on` only with
both flags and a threshold of 0.98, or not at all.

First shadow data (Phase 5 real-model bench, 18 qa_v1 questions then their v1 paraphrases, GPU):
9/18 paraphrase lookups would have hit at 0.95, all 9 reviewed as correct paraphrases; no
negative pairs were in that traffic, so it says nothing about false hits.

## Redis memory (`maxmemory 256mb`, `volatile-lru`)

Measured with `MEMORY USAGE` (`scripts/bench_cache.py`) and a 3 000-entry probe index:

| item | bytes |
|---|---:|
| L1 entry (key + answer JSON, real answers, n = 32) | 1 758 |
| L2 hash (tags, question, answer, FLOAT32 1024-dim vector, n = 32) | 7 474 |
| L2 hash + its share of the HNSW index (probe, 1.6 KB payload) | ~13 400 |
| **one cached answer (L1 + L2)** | **~15 100** |

256 MB therefore holds about **17 000 cached answers** (24 h TTL: 17 000 distinct verified answers
a day per instance), plus rate-limit counters (a few bytes per client and window). The vector
index grows in blocks of 1 024 vectors and its capacity doubles (4.3 MB at 1 000 entries, 16.9 MB
at 3 000), so the usable figure is lower near the limit; at that point `volatile-lru` evicts the
least recently used entries (all cache keys have a TTL, rate-limit keys too), which costs hit rate,
not correctness. `maxmemory` is set in docker-compose (`REDIS_MAXMEMORY`, default 256mb).

## Alternatives considered

| Alternative | Why not |
|---|---|
| Delete cache entries of the documents an answer cited | Wrong when a document is **added**: the old answer cited nothing from the new document but may now be incomplete or wrong. Also requires reverse indexes and races with concurrent writes. |
| Short TTL only | Serves stale answers until the TTL expires, and a short TTL lowers the hit rate. |
| No semantic cache | Paraphrases miss; most repeated enterprise questions are paraphrases. |
| Lower similarity threshold (0.90) | More hits but more wrong hits; 0.95 plus number/date matching favours correctness. |
| L2 on at 0.95 from the start | Measured on the holdout set: 6 false hits out of 24 negatives (4 negation, 2 antonym) against 3 of 16 paraphrases served. Shadow first. |
| L2 on at 0.995 (zero false hits in-sample) | 0 % paraphrase hits: the lookup costs time and saves nothing. |
| Embedding-free paraphrase rules, or an NLI model on the pair | An NLI check per hit adds a model and its latency to the hit path; revisit if shadow data shows L2 is worth it. |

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
- Integration tests (Redis testcontainer, `tests/integration/test_cache_and_observability.py`):
  exact hit, semantic paraphrase hit (`on`), 2023/2024 and Madde 17/18 never hit, English never
  hits Turkish, bypass, refusals not cached, invalidation on upload and on delete, a model or
  reranker change misses, shadow mode logs and does not serve, `signature_blocked` counted,
  Redis down, Redis database != 0 disables only L2.
- Calibration: `evals.tools.calibrate_cache` on `cache_pairs_v1` and `cache_pairs_holdout_v1`.
- Metrics: hit rate by type and the shadow hit rate from `query_logs` (`/v1/metrics`).

## Revisit when

- Collections become large and change often enough that whole-collection invalidation makes the
  hit rate too low.
- Shadow data is available (the on/off decision above), or the embedding model changes (the
  calibration is valid for bge-m3 only).
