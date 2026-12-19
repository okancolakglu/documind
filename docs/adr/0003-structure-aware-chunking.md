# ADR-0003: Structure-aware recursive chunking with contextual headers

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md), [ADR-0005](0005-hallucination-defense-and-guardrails.md)

## Context

Chunk boundaries decide what can be retrieved and cited. Enterprise documents (policies,
contracts, manuals) are hierarchical: a paragraph often only makes sense together with its section
heading. Citations must point to a page range. Chunking must also be **deterministic**, so eval
results are reproducible and re-indexing produces stable chunks.

## Decision

- **Recursive, structure-aware splitting:** split on headings first, then paragraphs, then
  sentences, and fall back to a hard token split only when one sentence exceeds the budget.
- **Size:** target **~450 tokens** per chunk with **~15% overlap** between neighbouring chunks of
  the same section (`CHUNK_TARGET_TOKENS`, `CHUNK_OVERLAP_RATIO`). Tokens are counted with the
  embedding model's tokenizer.
- **Metadata per chunk:** `section_path` (heading chain, e.g. `"2 Policy > 2.3 Remote work"`),
  `page_start`, `page_end`, `token_count`, `chunk_index`.
- **Contextual chunk header:** the **embedded** text is `section_path + "\n\n" + content`, so the
  vector carries the section context. `content` is stored without the header. Lexical search gets
  the same context because `tsv` weights `section_path` as `A` and `content` as `B`.
- Parsers (`services/ingestion/parsers/`) produce a common structure (blocks with heading level
  and page number), so the chunker does not depend on the file format.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Fixed-size character/token windows | Cuts through sentences and sections; loses heading context; worse citations. |
| Pure semantic chunking (embedding-similarity breakpoints) | Expensive (embeds every sentence), non-deterministic across model versions, and the published gains over good structural chunking are disputed. |
| One chunk per page | Pages are layout units, not meaning units; sizes vary widely. |
| LLM-generated contextual summaries per chunk | Paid API calls at ingestion time and non-deterministic; the heading chain gives most of the benefit for free. |

## Consequences

**Positive**

- Deterministic, cheap, reproducible; chunks align with how humans cite documents.
- Page ranges allow server-side citation enrichment (ADR-0005).
- Heading context helps both dense and lexical retrieval.

**Negative / costs**

- Quality depends on parsers detecting headings; documents with poor structure degrade to
  paragraph/sentence splitting.
- Overlap increases index size by ~15%.

## Verification

- Unit tests (pure functions): heading/paragraph/sentence precedence, token budget respected,
  overlap ratio, correct `section_path` and page ranges, deterministic output for the same input.
- Eval: chunking changes are judged by the retrieval metrics gate (ADR-0008).

## Revisit when

The eval set shows that a different chunking strategy improves Hit@k/nDCG beyond tolerance.
