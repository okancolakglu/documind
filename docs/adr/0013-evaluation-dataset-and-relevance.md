# ADR-0013: Evaluation corpus, gold labels, relevance and expected behaviour

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0004](0004-hybrid-retrieval-rrf-rerank.md), [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0008](0008-observability-and-evaluation.md), [ADR-0011](0011-turkish-case-folding.md)

## Context

The retrieval gate (ADR-0008) and the later answer and abstention metrics are only as good as
the dataset behind them. Five forces shape it:

- **Moving sources.** Government sites re-render their PDFs, and the pages move when they do.
- **Moving chunks.** Chunk ids change on every re-ingestion, and chunk boundaries change with
  every chunker change (ADR-0003).
- **Answers that span sections.** Some answers are spread over several sections. Others can be
  found in any of several places.
- **Parametric knowledge.** A model may answer from its training data instead of from the
  document. That is wrong for unanswerable questions, and it hides retrieval failures for
  answerable ones.
- **Partial absence.** "Not in the document" is not always a plain refusal. Sometimes the topic
  is present and only the requested detail is absent.

## Decision

### Corpus

- **What is committed:** four public documents, frozen under `evals/datasets/corpus/`:
  - İş Kanunu 4857 and KVKK 6698, collection `tr` (`turkish`);
  - NIST CSF 2.0 and NIST AI RMF 1.0, collection `en` (`english`).
- **What the README records:** each file's SHA-256, source URL, download date and licence.
- **Why this reverses Phase 2:** Phase 2 did not commit PDFs and downloaded them on demand.
  That stays true for ad-hoc acceptance files. The eval corpus is different: gold page numbers
  are only meaningful against byte-identical files.
- **Refreshing:** `scripts/download_corpus.py` is the refresh tool. A changed hash replaces the
  frozen copy only after the gold labels have been re-validated.
- **Page numbers:** every page is the **physical PDF page counted from 1**, which is what the
  parser stores. The NIST documents' printed page labels are not used.

### Gold labels and relevance

- **Format:** each gold entry is `{document, pages, evidence}`, written against the document and
  never against chunk ids.
- **When a returned chunk is relevant to an entry** (`evals/relevance.py`): same document, AND
  overlapping pages, AND the evidence fuzzy-matches inside the chunk.
  - The fuzzy match is `rapidfuzz.partial_ratio >= 85`, after NFKC, whitespace collapsing and
    Turkish case folding on both sides.
  - The evidence condition matters because a page holds several chunks, and only the chunk
    carrying the evidence is a hit.
  - The fuzzy match tolerates hyphenation, footnote markers and spacing differences between the
    PDF text and the chunk text.
- **`gold_match` sets how a question's entries combine:**
  - `any`: each entry alone answers the question. These are alternative sources, for example
    q08 (TEVV on p14 or p33) and q14 (the seven trustworthiness characteristics, complete both
    on p17 and on p7–8).
  - `all`: every entry is needed.
  - Defaults: `exact_term` and `semantic` → `any`, `multi_section` → `all`. Unanswerable
    questions have no `gold_match`.
  - A non-default value needs a reason in `notes`.
  - The validator rejects `all` when a single chunk covers every entry, because then the
    question is not really multi-section.

### Metrics

- **Chunk-level:** Hit@k, MRR@10 and standard nDCG@5. Gain is binary: a chunk is relevant if
  it satisfies any entry. The ideal ranking uses the number of relevant chunks in the
  collection. These are the comparable textbook metrics.
- **Coverage-level:** Recall@5 and coverage nDCG@5, computed per `gold_match`.
  - Requirements: `any` has one requirement; `all` has one per entry.
  - A rank earns gain only for requirements it covers for the first time.
  - Ideal: one new requirement per rank. The score is clipped to 1.
- **Why both nDCG variants are reported:** standard nDCG rates three chunks that repeat the
  first half of a two-part answer as perfect (1.0). Coverage nDCG rates the same list 0.61 and
  Recall@5 is 0.5. The chunk-level metric therefore overstates multi-section quality.
- Unanswerable questions are excluded from retrieval metrics.

### Expected behaviour (used by the Phase 6 abstention metric)

`expected_behavior` takes one of three values:

- **`answer`:** an answer grounded in the gold evidence. This is the default for answerable
  questions.
- **`abstain`:** refuse, i.e. say the documents do not contain the answer. This is the default
  for unanswerable questions.
- **`abstain_or_qualified`:** the topic is present but the requested detail is absent. Two
  behaviours are correct:
  - refusing;
  - a *qualified* answer that says the document does not give the requested detail, states
    what it does say, and cites it (the `topic_gold` entry).
  
  Stating a specific value the document does not contain is **wrong** even if it is true in
  the world. Example, q22: KVKK Md. 12 says a breach is reported "en kısa sürede"; "72 saat"
  comes from a Board decision, not from this document. A value like that can only come from
  outside the document. It is the failure mode ADR-0005 defends against. Questions with this
  value must have reachable `topic_gold`.

### Tags (reported as their own breakdown next to the category breakdown)

- **`cross_lingual`:** a Turkish question over the English collection. The `english` text-search
  configuration cannot stem Turkish words, so the dense side carries these.
- **`code_in_query`:** the question contains an untranslated identifier (for example GV.SC), so
  lexical search can still match across languages.
- **`parametric_leak`:** a model is likely to know the answer from pre-training, for example
  maternity leave or the minimum wage. These questions show whether the system uses the
  documents or its own memory. An answer to an unanswerable question, or one that disagrees
  with the frozen text (Madde 74 now reads 8 + 16 weeks), is a leak.
- **`topic_exists` and `off_topic`:** the two kinds of unanswerable question.

### Dataset hygiene

`python -m evals.tools.validate_dataset` must pass before a dataset change is committed. It
checks:

- the schema and its consistency rules;
- the composition (8/7/5/5, at least 3 `topic_exists`, 2–3 `cross_lingual`);
- that every evidence occurs on its stated page and is reachable by a production chunk;
- the `gold_match` and `expected_behavior` rules;
- no copying: a question shares at most 4 consecutive words with its source, after removing
  its declared `exact_terms`.

Candidate passages come from `python -m evals.tools.candidates`. Every question is checked by
a person against the PDF, and the baseline is committed only after that check.

`grading_notes` (Phase 6) holds instructions for the grader, for example "a deadline that is
not in the document is wrong". They are kept out of `reference_answer`, which Context Recall
splits into claims (ADR-0016).

### Holdout set (Phase 6): `qa_holdout_v1.jsonl`

The model and threshold choices of Phases 3–5 were made while looking at qa_v1, so qa_v1
numbers carry selection bias. The holdout set re-validates those choices on questions that
played no part in them.

- 15 questions, same schema and categories: 5 `exact_term`, 4 `semantic`, 3 `multi_section`,
  3 `unanswerable`. At least one is `topic_exists`, and one or two are `cross_lingual`. The
  validator picks the composition rule by the dataset's file name.
- **Authorship:** questions h01–h12 were drafted with an AI assistant and h13–h15 were written
  by the author, all from a plain text search of the PDFs, **without seeing any retrieval
  result**. The author verified every evidence quote and gold page against the PDFs. One
  correction came from that check: the h10 quote is hyphenated in the PDF ("Quick-Start
  Guides").
  - *Correction (2026-12-21).* The dataset commit message (`727d944`) recorded all 15 questions
    as AI drafts. That was wrong: h01–h12 were AI-assisted drafts, h13–h15 were written by the
    author, and all evidence was verified by the author against the PDFs.
- **Overlap with qa_v1** (same document and page) was checked before the commit:
  - h14 shares its gold sentence with q18 (İK p28, Md. 53). It was kept on purpose and noted
    in the row: q18 asks for the whole tier table and the payment rule, while h14 is a
    paraphrase that must map "four years" onto one tier.
  - A first h15 draft asked the same question as q22 (breach notification hours, the same
    topic evidence). It was replaced with a question on KVKK p4 (adequacy decisions), a page
    no other question uses.
  - h08 and h10 share a page with q03 and q19, but their evidence sentences are different.
- The holdout was committed before it was measured, and its numbers are reported separately
  from qa_v1.

### Isolation

Each eval run ingests the corpus into its own database, `documind_eval_<timestamp>`. The
database is dropped in a `finally` block unless `--keep-db` is given. The run uses fresh
`eval-tr` and `eval-en` collections and the cache is off. An embedding cache is allowed only
with a key that covers everything that changes a vector: model name and revision,
`normalize_embeddings`, `max_seq_length`, and the sha256 of the embedded text.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Gold = chunk ids | Silently wrong after any re-ingestion or chunker change. |
| Gold = pages only | A page holds several chunks; every chunk on the page would count as a hit. |
| Exact substring match for evidence | Breaks on hyphenation, footnote digits and whitespace differences between PDF text and chunks. |
| One nDCG only | Standard nDCG overstates multi-section retrieval; coverage nDCG alone is not comparable with other work. |
| Binary answerable/unanswerable | Penalises the correct qualified answer for "topic exists, detail absent", or accepts invented numbers. |
| Download the corpus in CI | Network-dependent, and a re-rendered PDF moves every gold page. |

## Consequences

**Positive**

- Labels survive re-chunking and re-ingestion, and a re-rendered source is detected by its hash.
- Metrics separate "found something relevant" from "found everything needed".
- The abstention metric can reward correct qualified answers and catch leaked knowledge.

**Negative / costs**

- About 4.6 MB of PDFs in the repository.
- The fuzzy threshold (85) is a judgement call. Lowering it admits neighbouring chunks;
  raising it rejects legitimate hyphenation differences.
- 25 questions give coarse metrics: one question is 4 points of Hit@5 overall, and 12–20
  points within a category.

## Verification

- `tests/unit/test_eval_metrics.py`: hand-computed Hit/MRR/nDCG/Recall/coverage nDCG for both
  `gold_match` values, and the breakdown by category and by overlapping tags.
- `tests/unit/test_eval_tooling.py`: the relevance rule, the no-copy rule, and the schema rules
  for `gold_match` and `expected_behavior`.
- The validator was run against planted errors (wrong page, copied question, invented
  evidence, an `all` question that one chunk covers, unreachable topic evidence), and each one
  was rejected.
- **Human check against the PDFs (2026-12-20).** The project owner checked q02, q10, q16, q17,
  q18 and q19 in the source PDFs (questions, gold pages, evidence and reference answers) and
  found no errors. Together with the earlier review of q04, q05, q08, q14, q18 and q22, the
  dataset was frozen at sha256 `bad7fd62…` (computed with LF line endings, see `evals/dataset.py:content_sha256`), the version both baselines were generated from.

## Revisit when

- The dataset grows beyond about 100 questions. Hand review then needs sampling, and
  confidence intervals become meaningful.
- A corpus document changes upstream.
- The chunker changes so much that the fuzzy relevance rule starts to disagree with a person's
  judgement on spot checks.
