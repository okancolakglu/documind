# ADR-0011: Application-side case folding for lexical search

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0003](0003-structure-aware-chunking.md), [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md)

## Context

Lexical retrieval uses `tsvector` / `tsquery` with a per-collection text-search configuration
(`simple`, `turkish`, `english`). Postgres lower-cases tokens with the **database locale**
(`en_US.utf8` in the official image), not with the language of the configuration. Turkish has a
dotted and a dotless i: `I ↔ ı` and `İ ↔ i`. Under a non-Turkish locale, `lower('IŞIK')` is
`'işik'`, a different word from `'ışık'` (light).

We measured it on the compose database (PostgreSQL 17, `en_US.utf8`, locale provider `libc`)
before deciding. The document is `"İzin IŞIK ılık"`, and each column is a query run through
`plainto_tsquery` with the same configuration (`t` = match):

| config | text | izin | İzin | ışık | IŞIK | işik | ılık | ilik |
|---|---|---|---|---|---|---|---|---|
| simple | raw | t | t | **f** | t | t | t | f |
| turkish | raw | t | t | **f** | t | t | t | f |
| turkish | app-folded | t | t | **t** | t | f | t | f |

`to_tsvector('simple', 'İzin IŞIK ılık')` is `'izin':1 'işik':2 'ılık':3`. The user's query
"ışık" never matches "IŞIK" in the document. "işik", which is not a Turkish word, does. The
`turkish` configuration has the same problem, because folding happens before stemming. Headings
and statute texts (İş Kanunu) are often in capitals, so this is a real recall loss, not a
corner case.

Python's `str.casefold()` is also locale-independent and has its own trap: `"İ".casefold()` is
`"i̇"` (i + U+0307 COMBINING DOT ABOVE), which matches neither "i" nor "İ".

## Decision

Fold case **in the application**, the same way on both sides:

- `documind.domain.text.fold_case(text, language)`. It applies NFKC, then for `language="tr"`
  maps `I → ı` and `İ → i` before `casefold()`; otherwise `İ → i`. In both cases it then removes
  any stray `i + U+0307`. It is pure and pinned by unit tests.
- `fold_language_for(ts_config)`: `turkish` → `"tr"`; `simple` and `english` → `"neutral"`.
- Migration 0002 adds `chunks.search_section` and `chunks.search_text`. The ingestion pipeline
  fills them with `fold_case(section_path | content, language)`. `content` and `section_path`
  stay unchanged for display and citations.
- `tsv` is regenerated from the folded columns:
  `setweight(to_tsvector(ts_config, coalesce(search_section, '')), 'A') ||
  setweight(to_tsvector(ts_config, search_text), 'B')`. The GIN index is recreated.
- Phase 3's lexical query must pass the user's query through the **same**
  `fold_case(query, fold_language_for(collection.ts_config))` before `plainto_tsquery`.
  Otherwise the two sides disagree again.

## Alternatives considered

| Alternative | Why not |
|---|---|
| A Turkish database locale or ICU collation (`tr-x-icu`) | `to_tsvector` lower-cases with the database's `LC_CTYPE`, not with a column collation. It would have to be the whole cluster's locale, and then `english` collections would get Turkish rules (`I → ı` breaks English "IN" → "ın"). |
| A custom text-search dictionary or parser in C | Server-side native code to build, ship and keep current; not available on managed Postgres. |
| `unaccent` / `translate()` in SQL | Accent stripping changes meaning in Turkish (ı/i, ş/s are different letters), and SQL `translate` cannot tell Turkish from English collections without the same branching we do in Python. |
| Do nothing; rely on the vector side for recall | The lexical side exists for exact terms and article numbers (ADR-0004); losing every all-caps heading defeats it. |

## Consequences

**Positive**

- Measured, deterministic behaviour that does not depend on the server's locale. Unit tests
  pin it, and an integration test re-measures it against Postgres.
- Turkish and English collections live in one database, each with the right folding.

**Negative / costs**

- Two extra text columns per chunk (roughly the size of `content` again).
- One rule to remember: every lexical query must use `fold_case`. Phase 3 puts it inside the
  lexical retriever, so callers cannot skip it.
- `simple` (neutral) collections still cannot match "ışık" to "IŞIK": with no language there is
  no correct rule for `I`. Turkish content should use a `turkish` collection.
- Rows that existed before migration 0002 got SQL `lower()` as a placeholder and need a
  re-index. There were none in Phase 1.

## Verification

- `tests/unit/test_text.py`: the `casefold()` pitfall, `IŞIK → ışık` (tr) and `işik`
  (neutral), decomposed İ, ligatures.
- `tests/integration/test_ingestion_pipeline.py::test_turkish_case_folding_raw_postgres_vs_app_folded`
  prints the table above from a live Postgres. It asserts that the raw path still fails for
  "ışık", which flags a Postgres behaviour change. It asserts that the folded path matches
  izin/İzin/ışık/IŞIK/ılık and not "ilik" or "işik", both through ad-hoc `to_tsvector` and
  through the real `chunks.tsv` column.

## Revisit when

Postgres gains language-aware case folding in text search, or a collection language needs
rules beyond Turkish (for example Azerbaijani, which shares the dotted/dotless i).
