# Phase 6 results

Frozen copies of the Phase 6 evaluation run (2026-12-21). The live run directory
`evals/reports/` is gitignored; these files are the ones the README and the ADRs cite.

| Folder | What |
|---|---|
| [full/](full/) | The answer-level run: `summary.md` (start here), `report.json`, the frozen judge verdicts, the flip pass, the human labels and the judge run manifest. `eval_runs` row `0d8dac68-217d-4658-ab07-a669f4d25092` |
| [holdout-retrieval/](holdout-retrieval/) | Retrieval-only run on the 15-question holdout, with the gate calibration |

## What the numbers support

**Main claims rest on deterministic metrics**: retrieval (Hit@5, MRR@10, Recall@5,
coverage nDCG@5 with bootstrap CIs and paired C−A / C−B), rule-based abstention accuracy and
the citation verification statistics. The LLM-judge metrics are in the appendix only (below).

### Which A/B/C comparison claims hold

Paired bootstrap, 95% CI, same questions in both arms (tables in
[full/summary.md](full/summary.md)). A difference whose interval includes 0, a bound of
exactly 0.000 included, is **not** called an improvement.

| Dataset | Difference | Hit@5 | MRR@10 | Recall@5 | cov nDCG@5 |
|---|---|---|---|---|---|
| qa_v1 (n=20) | C−A | +0.100 [0.000, 0.250] | +0.064 [−0.082, 0.227] | +0.125 [0.000, 0.275] | +0.098 [−0.029, 0.249] |
| qa_v1 (n=20) | C−B | +0.150 [0.000, 0.350] | **+0.174 [0.047, 0.324]** | +0.150 [0.000, 0.325] | **+0.163 [0.034, 0.331]** |
| holdout (n=12) | C−A | −0.167 [−0.500, 0.167] | −0.090 [−0.292, 0.077] | −0.208 [−0.542, 0.167] | −0.148 [−0.377, 0.065] |
| holdout (n=12) | C−B | +0.083 [−0.250, 0.417] | +0.135 [−0.102, 0.385] | 0.000 [−0.333, 0.333] | +0.082 [−0.185, 0.348] |

Defensible:

- **On qa_v1, reranking improves the ranking over hybrid without a reranker (C−B): MRR@10
  +0.17 and coverage nDCG@5 +0.16, both intervals above 0.** qa_v1 is the set the reranker
  and its budget were chosen on (ADR-0012), so this holds on the tuning set only.

Not defensible:

- C better than A (vector only) on any metric: every qa_v1 interval includes 0.
- C finding the gold evidence more often than B (Hit@5, Recall@5): the lower bounds are 0.
- Any difference on the holdout, in either direction: every interval includes 0. In
  particular, "C is worse than A on the holdout" is not shown either; the negative point
  estimates are a warning, not a result.
- That the qa_v1 C−B gain generalises: the holdout does not confirm it.

C's qa_v1 Hit@5 of 1.000 [1.000, 1.000] is a degenerate bootstrap interval: every question
was a hit, so every resample is too. It does not mean the uncertainty is zero (with n = 20 a
true hit rate well below 1 is still plausible).

### Holdout: where vector-only finds the evidence and the others do not

Explanations, not changes: no retrieval setting was changed because of these. The causes are
likely ones read off the rankings, not tested one by one.

| Question | A vector | B hybrid | C rerank | Likely cause |
|---|---|---|---|---|
| h03 (KVKK md. 18 fines, exact term) | rank 1 | miss (rank 6) | rank 1 | Lexical arm: any-match on frequent legal terms ("Madde", "idari para cezası") brings many fine articles; RRF pushes the vector hit down. The reranker restores it |
| h09 (KVKK deletion + sanction, multi-section) | rank 1 | miss (rank 7) | rank 1 | Same lexical dilution; the reranker restores it |
| h07 (Turkish question, English CSF, `cross_lingual`) | rank 1 | miss | miss | Cross-lingual: the lexical arm cannot match Turkish words in an English document and only adds noise to RRF; the vector hit falls out of the 20 rerank candidates or is demoted by the reranker |
| h06 ("how much AI risk to accept", semantic) | rank 2 | rank 2 | miss | Reranker: the answer passage speaks of *risk tolerance*; passages with the question's surface words ("AI risk", "organization") score higher |
| h14 ("4 years, paid holiday", semantic paraphrase) | rank 5 | rank 5 | miss (rank 8) | Paraphrase gap: the law says *yıllık ücretli izin* and a 1–5 year band; A and B find it only at rank 5, and reranking moves it just out of the top 5 |

"A finds, B misses": h03, h07, h09. "A finds, C misses": h06, h07, h14. The code-in-query
question (h01) is found by C and missed by A and B.

### Selection bias: the holdout reverses the qa_v1 picture

On qa_v1, production retrieval (C, hybrid + rerank) has Hit@5 **1.00** (20/20). On the
15-question holdout, written after the reranker and threshold were chosen, C **missed the
gold evidence on 3 of 12 answerable questions** (h06, h07, h14; Hit@5 0.75), and the paired
C−A Hit@5 difference is −0.17 [−0.50, 0.17]. qa_v1 was used to choose the reranker and its
budget (ADR-0012), so its numbers carry selection bias; the holdout is the fairer estimate, and
with n = 12 its intervals are wide. gte stays the reranker and the evidence threshold stays
0.40: the decision was to report this honestly, not to tune on the holdout.

### Over-refusal: h05

h05 had the gold evidence in the top 5 (top rerank score 0.73, well above the gate) and the
LLM still answered "not in the documents". This is an over-refusal: the guardrails trade
false refusals for not answering without evidence. The same pattern appears in qa_v1 (q16
refused; q14 refused after its citations failed verification).

### Layer 2 caught what the gate let through: h12

h12 asks for a CVSS threshold that no document in the corpus gives. Its top rerank score was
0.409, just above the 0.40 evidence gate, so the gate let it through to the LLM. The LLM set
`answerable` = false and refused (in all three configurations). The second layer of the
hallucination defense (ADR-0005) worked where the first one was too permissive. h11 and h15
were also refused by the LLM after passing the gate.

### Judge reliability: appendix only

The judge (local `gemma3:12b`) decided against the system in **0 of 20** blind human-labelled
items; the human decided against it in 6, and the judge caught none of them. Kappa 0.00, class
"appendix only" by the rule pre-registered in ADR-0016. Faithfulness and context recall are
therefore **upper bounds from a lenient judge**, not estimates. The coding of the agreement
table was corrected after the results were seen (one direction for every task; no label
changed). The raw (−0.15) and the invalid mixed-direction (0.41) values are kept in the
appendix of `summary.md`. The judge ran only on configuration C, because of time and hardware
limits; the A/B/C comparison rests on the deterministic retrieval metrics.

Judge run-to-run stability: 24 of 24 re-judged calls returned identical outputs (fresh runner
per call, `keep_alive` 0). Stable, but lenient.

## Future work

- **The holdout is now a used test set.** Its results have been read, so it no longer gives
  an unbiased estimate for any decision taken after this run. If a retrieval setting
  (reranker, candidate budget, fusion, evidence threshold, lexical match) is changed because of
  these results, a new holdout (`qa_holdout_v2`), written before the change is measured, is
  required.
- Label sheets with explicit per-task options (`supported` / `unsupported`, `leak` /
  `no_leak`) instead of one yes/no column. The current sample is not relabelled: labelling
  again after seeing the results would be invalid.
