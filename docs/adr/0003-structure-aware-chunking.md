# ADR-0003: Structure-aware recursive chunking with contextual headers

- **Status:** Accepted (amended in Phase 2: parsing, tokenizer, licences; Phase 3: structural markers, front-matter rules)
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
- **Structural markers (Phase 3).** Each collection stores a list of lower-case regexes
  (`collections.structural_markers`, migration 0003). The default list is stored on the row
  at creation time: `^madde\s+\d+`, `^(ek|geçici)\s+madde\s+\d+`, `^article\s+\d+`.
  Storing it means a later change of the defaults never silently re-chunks an existing
  collection. A body paragraph whose start matches a marker opens a sub-section: the marker,
  in the document's own spelling ("Madde 7", "GEÇİCİ MADDE 1"), becomes the last level of
  `section_path`. It stays there for the following paragraphs, and so for every chunk of a
  long article, until the next marker or heading. Two consequences:
  - chunks never mix two articles;
  - the article number is in the contextual header (`embed_text`) and, with weight A, in
    `tsv`, so "Madde 17" queries find the article.

  Patterns match **case-folded** text (`fold_case` with the collection language), not
  `re.IGNORECASE`. We measured that Python's IGNORECASE treats i, ı, I and İ as one letter
  (`re.match("ilik", "ILIK", re.I)` matches), so it conflates two Turkish letters, and it
  would be a different rule from lexical search (ADR-0011). Patterns with upper-case letters
  are rejected with 422. They run only on the first 80 characters of a paragraph, which bounds
  the cost of a bad user-supplied pattern. Measured on İş Kanunu: all 121 articles, 3 Ek and
  12 Geçici Madde are labelled.
- **Front matter and layout rules (Phase 3)** in the PDF style path:
  - PyMuPDF splits a visual row at tab-aligned columns ("Kanun Numarası" | ": 4857"). Line
    fragments on the same row (|Δy| ≤ 1.5 pt) are re-joined, and a row that reads
    "label : value" is never a heading;
  - a heading candidate with no body text before the next heading of the same or a higher
    level is demoted to body text (front-matter labels, layout noise). Stacked headings of one
    style are still an outline, because body text follows inside them;
  - superscript digit spans (footnote references such as "uzaktan çalışma⁵") are dropped. Left
    in, they glued onto the heading and, being non-bold, hid it from the bold rule;
  - a line opening a numbered clause ("Madde 14 -", "Geçici Madde 3 -") always starts a new
    paragraph, even inside a PDF text block, and is never a heading, even when bold.

  Regression tests cover the İş Kanunu front page and each rule. The corpus test checks the
  real file: page-1 headings are only "İŞ KANUNU" and the first chapter chain.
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
  produce noise headings; the Phase 3 rules removed the ones found on İş Kanunu.
- Overlap increases index size by ~15%.

### Known limitations (measured in Phase 3)

- **Definition articles are diluted.** A legal "definitions" article (KVKK MADDE 3: a dozen
  terms defined in one article) becomes one or two chunks. The chunk's embedding averages all
  definitions, so a question about one of them ranks it low. qa_v1 q12 ("which qualities must
  consent have to be valid?" vs the definition of *açık rıza*) is the worst question of the
  set: vector rank 7, lexical rank 19 ("onay" ≠ "rıza"), and the reranker prefers MADDE 5/6,
  which use the term without defining it. **Not changed** in Phase 3: a per-item split rule for
  definition lists would be tuned on a single question. Revisit when the dataset has more
  definition questions (Phase 6).
- **Repeated table headers.** A column header repeated on fewer than half of the pages
  ("Categories Subcategories" on 8 of the 48 AI RMF pages) stays in the text. Lowering the
  repeat threshold would also remove genuine headings (see `evals/tools/parse_report.py`).
- **Wrong bookmarks.** Some publishers' bookmarks lack the section numbers or point to the
  wrong page (NIST AI RMF). The parser matches bookmark titles to headings without the
  enumeration and looks one page further, then forward for long titles. If fewer than half
  of the bookmarks match, it falls back to the style heuristic.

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
