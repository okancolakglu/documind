# ADR-0003: Structure-aware recursive chunking with contextual headers

- **Status:** Accepted (amended in Phase 2: parsing, tokenizer, licences)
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
  the same section (`CHUNK_TARGET_TOKENS`, `CHUNK_OVERLAP_RATIO`). Overlap is made of whole
  sentences: the tail of the previous chunk that fits in the overlap budget. A sentence longer
  than the budget is not repeated. A new chunk starts at a paragraph boundary once the current
  one is at least half full.
- **Tokenizer:** a `TokenCounter` port (ADR-0007), by default tiktoken `cl100k_base`. This is an
  **approximation** of bge-m3's XLM-RoBERTa SentencePiece tokenizer: both are subword
  tokenizers of similar granularity, so sizes come out close but not equal (Turkish text
  usually needs somewhat more XLM-R tokens). The target is a size goal, not a hard limit:
  bge-m3 accepts up to 8192 tokens, so a 10–20% miss has no effect beyond the chunk size.
  Loading the model's own tokenizer only to count tokens would pull torch into the API image.
  `TOKENIZER=whitespace` exists for tests.
- **Metadata per chunk:** `section_path` (heading chain, e.g. `"2 Policy > 2.3 Remote work"`),
  `page_start`, `page_end`, `token_count`, `chunk_index`.
- **Contextual chunk header:** the **embedded** text is `section_path + "\n\n" + content`, so the
  vector carries the section context. `content` is stored without the header. Lexical search gets
  the same context because `tsv` weights `section_path` as `A` and `content` as `B`.
- Parsers (`services/ingestion/parsers/`) produce a common structure (`ParsedDocument`: text
  blocks with page, optional `page_end` and optional heading level), so the chunker does not
  depend on the file format.
- **PDF (PyMuPDF)** headings come from the document outline (TOC) when it has at least two
  entries; it is matched to text blocks on the same page. Otherwise a **line-level style
  heuristic** is used:
  - a line is a heading if it is larger than the body text (≥ 1.15 × the dominant size), or
    bold at body size when bold is rare in the document (≤ 35% of characters);
  - it must also be short, start a paragraph and contain no sentence punctuation at its end,
    and it must not look like a list item, a note ("(Ek fıkra …)") or a "key: value" line;
  - heading levels are ranked by font size. Bold headings stacked with no body text between
    them become an outline ("BİRİNCİ BÖLÜM > Genel Hükümler > Amaç ve kapsam"), and a lone
    heading in the same style is treated as a sibling of the previous one.

  Running headers, footers and page numbers (repeated text in the top or bottom 7% of the
  page) are removed. A paragraph that continues on the next page (no sentence end, next block
  starts lower-case) is merged and gets `page_end`, so citations show the right page range.
  Scanned PDFs without a text layer fail with a permanent error; OCR is out of scope.
- **Markdown:** ATX and setext headings; fenced code is kept as text and never read as
  headings; everything is page 1.
- **Licence note:** PyMuPDF is AGPL-3.0 (or commercial). That is fine for this open-source
  project. A closed-source deployment would need a commercial licence or a swap to `pypdf` /
  `pdfplumber` (MIT), with weaker layout information. The parser is behind one function
  (`parse_pdf`), so the swap is local.
- **Postgres stemming note:** the `turkish` Snowball stemmer is aggressive. For example it
  stems "izin" (leave/permission) to "iz", the same stem as "iz" (trace). This is accepted for
  lexical recall: the cross-encoder rerank (ADR-0004) restores precision. Case folding is a
  separate, measured problem, solved in ADR-0011.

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
  paragraph/sentence splitting. The style heuristic is tuned on real documents (İş Kanunu: 182
  headings with correct chains; NIST CSF 2.0 through its outline). Front matter can still
  produce noise headings, such as "Kanun Numarası".
- Overlap increases index size by ~15%.

## Verification

- Unit tests (pure functions): heading chain and sibling replacement, a chunk crossing a page
  break, sentence overlap inside a section and never across sections, hard word split,
  paragraph-boundary preference, empty / heading-only / very short documents.
- Parser tests on a PDF generated inside the test with Noto Sans (Helvetica has no ğ ş ı İ):
  Turkish characters survive extraction, levels follow font size, the outline wins over style,
  running headers and page numbers are dropped, a cross-page paragraph is merged, and corrupt
  or encrypted files fail permanently.
- `-m corpus` acceptance test on the real PDFs (scripts/download_corpus.py).
- Eval: chunking changes are judged by the retrieval metrics gate (ADR-0008).

## Revisit when

The eval set shows that a different chunking strategy improves Hit@k/nDCG beyond tolerance.
