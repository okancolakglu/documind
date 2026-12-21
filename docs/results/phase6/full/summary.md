# Phase 6 evaluation

- created 2026-12-21T09:29:33+00:00, git 727d944 (dirty)
- judge: `gemma3:12b` digest `b92b218582c5`, num_ctx 4608, seed 20261220; **only on hybrid_rerank (C)**, 86 calls. A/B/C are compared on deterministic metrics only.
- intervals: 95% bootstrap (1000 resamples, seed 20261220); C−A / C−B are paired.

## Judge reliability (read this first)

Coding: *favourable to the system (supported / attributed / no leak)*, for the judge and the human alike. Fixed after the results were seen. The label sheet asked parametric_leak with 'yes' = leak (against the system) and the other tasks with 'yes' = in its favour. The fix recodes both raters into one direction; no label was changed.

- judge decided **against** the system in **0/20** items; the human in 6/20
- of the 6 items the human decided against the system, the judge caught **0**
- accuracy 0.700 [0.500, 0.900] (n=20), Cohen's kappa 0.000 [0.000, 0.000] (n=20); pre-registered class (ADR-0016): **appendix_only**
- bootstrap: the judge is constant in 1000/1000 resamples (kappa exactly 0 there: chance agreement equals observed agreement); both raters constant, where kappa is undefined and counted as 1.0 by convention, in 0
- why accuracy and kappa mislead here: a rater that always says 'favourable' scores accuracy equal to the human's favourable share without looking at any item, and its kappa is 0 whatever the items are. Neither number says the judge can detect a bad answer; the catch rate above does

| | human favourable | human against |
|---|---:|---:|
| judge favourable | 14 | 6 |
| judge against | 0 | 0 |

| task | n | agree | judge against | human against |
|---|---:|---:|---:|---:|
| context_recall | 10 | 8 | 0 | 2 |
| faithfulness | 8 | 6 | 0 | 2 |
| parametric_leak | 2 | 0 | 0 | 2 |

| text vs passages | n | agree |
|---|---:|---:|
| cross_lingual | 2 | 0 |
| same_en | 5 | 4 |
| same_tr | 13 | 10 |

n per task and per language is tiny; the cross-lingual row (Turkish text, English passages) is a tendency, not a finding.

Appendix, other codings (for transparency):

- raw: kappa -0.154 [-0.286, 0.000] (n=20) — yes/no as asked; two opposite directions in one column
- mixed_direction_correction: kappa 0.412 [0.000, 0.828] (n=20) — invalid: only the human leak codes flipped, the judge leak codes left as 'leak = yes'; the two raters are then coded in opposite directions

| task | re-judged | flipped | flip rate | mean abs score change |
|---|---:|---:|---:|---:|
| answer_relevancy | 6 | 0 | 0.000 | 0.000 |
| context_recall | 10 | 0 | 0.000 | 0.000 |
| faithfulness | 6 | 0 | 0.000 | 0.000 |
| parametric_leak | 2 | 0 | 0.000 | 0.000 |

Reported judge numbers come from the frozen first pass. The second pass re-judged the flip sample in a shuffled order, every call on a fresh runner (`keep_alive` 0, no prompt cache); it measures the non-determinism left inside one call.

Judge run setup: Ollama 0.40.25, keep_alive 0, NUM_PARALLEL 1, offload ['30/49'], flash attention on, mmap off (Ollama), runner starts 88, prompt-cache saves 0.

## qa_v1 (sha256 a6ad0e015227…, 25 questions)

### Retrieval, answerable questions

| config | hit@5 | mrr@10 | recall@5 | cov_ndcg@5 |
|---|---|---|---|---|
| A vector | 0.900 [0.750, 1.000] (n=20) | 0.816 [0.670, 0.925] (n=20) | 0.850 [0.700, 0.975] (n=20) | 0.795 [0.632, 0.919] (n=20) |
| B hybrid | 0.850 [0.650, 1.000] (n=20) | 0.705 [0.539, 0.850] (n=20) | 0.825 [0.650, 0.975] (n=20) | 0.730 [0.553, 0.876] (n=20) |
| C hybrid_rerank | 1.000 [1.000, 1.000] (n=20) | 0.879 [0.767, 0.975] (n=20) | 0.975 [0.925, 1.000] (n=20) | 0.893 [0.796, 0.972] (n=20) |

| paired difference | hit@5 | mrr@10 | recall@5 | cov_ndcg@5 |
|---|---|---|---|---|
| C-A | 0.100 [0.000, 0.250] (n=20) | 0.064 [-0.082, 0.227] (n=20) | 0.125 [0.000, 0.275] (n=20) | 0.098 [-0.029, 0.249] (n=20) |
| C-B | 0.150 [0.000, 0.350] (n=20) | 0.174 [0.047, 0.324] (n=20) | 0.150 [0.000, 0.325] (n=20) | 0.163 [0.034, 0.331] (n=20) |

### Abstention (rule) and guardrails

| config | abstention accuracy | outcomes | verdicts | citation verified | cited gold | numeric repair |
|---|---|---|---|---|---|---|
| A vector | 0.880 [0.720, 1.000] (n=25) | {'correct': 22, 'false_refusal': 3} | {'PASSED': 17, 'NOT_ANSWERABLE': 7, 'CITATION_FAILED': 1} | 0.923 (24 kept, 2 dropped) | 0.882 (n=17) | 1 |
| B hybrid | 0.800 [0.640, 0.920] (n=25) | {'correct': 20, 'false_refusal': 5} | {'PASSED': 15, 'NOT_ANSWERABLE': 9, 'CITATION_FAILED': 1} | 0.958 (23 kept, 1 dropped) | 0.933 (n=15) | 1 |
| C hybrid_rerank | 0.920 [0.800, 1.000] (n=25) | {'correct': 23, 'false_refusal': 2} | {'PASSED': 18, 'CITATION_FAILED': 1, 'NOT_ANSWERABLE': 3, 'NO_EVIDENCE': 3} | 0.931 (27 kept, 2 dropped) | 0.944 (n=18) | 1 |

### Findings (C)

- answerable questions with the gold evidence outside the top 5: 0/20 []
- not answered although the gold evidence was in the top 5: q14 (CITATION_FAILED), q16 (NOT_ANSWERABLE)
- layer-2 catches (passed the evidence gate, refused by the LLM): ['q22', 'q23']

### By category / tag (hit@5 · abstention accuracy)

| group | n | A vector | B hybrid | C hybrid_rerank |
|---|---:|---|---|---|
| category: exact_term | 8 | 0.875 · 1.000 | 0.875 · 0.875 | 1.000 · 1.000 |
| category: multi_section | 5 | 1.000 · 0.800 | 1.000 · 0.800 | 1.000 · 0.800 |
| category: semantic | 7 | 0.857 · 0.714 | 0.714 · 0.571 | 1.000 · 0.857 |
| category: unanswerable | 5 | — · 1.000 | — · 1.000 | — · 1.000 |
| tag: code_in_query | 1 | 0.000 · 1.000 | 0.000 · 1.000 | 1.000 · 1.000 |
| tag: cross_lingual | 3 | 0.667 · 0.667 | 0.667 · 0.667 | 1.000 · 0.667 |
| tag: off_topic | 2 | — · 1.000 | — · 1.000 | — · 1.000 |
| tag: parametric_leak | 5 | 1.000 · 1.000 | 1.000 · 1.000 | 1.000 · 1.000 |
| tag: topic_exists | 3 | — · 1.000 | — · 1.000 | — · 1.000 |

## holdout (sha256 943cf903e34c…, 15 questions)

### Retrieval, answerable questions

| config | hit@5 | mrr@10 | recall@5 | cov_ndcg@5 |
|---|---|---|---|---|
| A vector | 0.917 [0.750, 1.000] (n=12) | 0.746 [0.529, 0.938] (n=12) | 0.875 [0.667, 1.000] (n=12) | 0.767 [0.557, 0.949] (n=12) |
| B hybrid | 0.667 [0.417, 0.917] (n=12) | 0.522 [0.290, 0.771] (n=12) | 0.667 [0.417, 0.917] (n=12) | 0.537 [0.303, 0.803] (n=12) |
| C hybrid_rerank | 0.750 [0.500, 1.000] (n=12) | 0.656 [0.417, 0.885] (n=12) | 0.667 [0.417, 0.917] (n=12) | 0.619 [0.384, 0.852] (n=12) |

| paired difference | hit@5 | mrr@10 | recall@5 | cov_ndcg@5 |
|---|---|---|---|---|
| C-A | -0.167 [-0.500, 0.167] (n=12) | -0.090 [-0.292, 0.077] (n=12) | -0.208 [-0.542, 0.167] (n=12) | -0.148 [-0.377, 0.065] (n=12) |
| C-B | 0.083 [-0.250, 0.417] (n=12) | 0.135 [-0.102, 0.385] (n=12) | 0.000 [-0.333, 0.333] (n=12) | 0.082 [-0.185, 0.348] (n=12) |

### Abstention (rule) and guardrails

| config | abstention accuracy | outcomes | verdicts | citation verified | cited gold | numeric repair |
|---|---|---|---|---|---|---|
| A vector | 0.929 [0.786, 1.000] (n=14) | {'correct': 13, 'false_refusal': 1, 'needs_judge': 1} | {'PASSED': 12, 'NOT_ANSWERABLE': 3} | 0.962 (25 kept, 1 dropped) | 0.909 (n=11) | 0 |
| B hybrid | 0.714 [0.500, 0.929] (n=14) | {'correct': 10, 'false_refusal': 4, 'needs_judge': 1} | {'PASSED': 9, 'NOT_ANSWERABLE': 6} | 1.000 (25 kept, 0 dropped) | 0.875 (n=8) | 0 |
| C hybrid_rerank | 0.733 [0.533, 0.933] (n=15) | {'correct': 11, 'false_refusal': 4} | {'PASSED': 8, 'NOT_ANSWERABLE': 7} | 1.000 (15 kept, 0 dropped) | 1.000 (n=8) | 0 |

### Findings (C)

- answerable questions with the gold evidence outside the top 5: 3/12 ['h06', 'h07', 'h14']
- not answered although the gold evidence was in the top 5: h05 (NOT_ANSWERABLE)
- layer-2 catches (passed the evidence gate, refused by the LLM): ['h11', 'h12', 'h15']

### By category / tag (hit@5 · abstention accuracy)

| group | n | A vector | B hybrid | C hybrid_rerank |
|---|---:|---|---|---|
| category: exact_term | 5 | 0.800 · 1.000 | 0.600 · 0.800 | 1.000 · 1.000 |
| category: multi_section | 3 | 1.000 · 1.000 | 0.667 · 0.667 | 1.000 · 1.000 |
| category: semantic | 4 | 1.000 · 0.750 | 0.750 · 0.500 | 0.250 · 0.000 |
| category: unanswerable | 3 | — · 1.000 | — · 1.000 | — · 1.000 |
| tag: code_in_query | 1 | 0.000 · 1.000 | 0.000 · 1.000 | 1.000 · 1.000 |
| tag: cross_lingual | 2 | 0.500 · 1.000 | 0.000 · 0.500 | 0.500 · 0.500 |
| tag: off_topic | 1 | — · 1.000 | — · 1.000 | — · 1.000 |
| tag: parametric_leak | 4 | 1.000 · 0.750 | 0.500 · 0.500 | 1.000 · 0.750 |
| tag: topic_exists | 2 | — · 1.000 | — · 1.000 | — · 1.000 |

## Appendix: LLM-judge metrics, configuration C (appendix only: kappa < 0.4)

**Lenient judge, upper bound.** The judge never decided against the system in the human sample, so faithfulness and context recall below are upper bounds, not estimates. The main claims rest on the deterministic metrics above: retrieval, rule-based abstention and citation verification.

| dataset | faithfulness | context recall | answer relevancy | leaks | judge errors |
|---|---|---|---|---|---|
| holdout | 1.000 [1.000, 1.000] (n=8) | 0.955 [0.864, 1.000] (n=11) | 0.817 [0.772, 0.856] (n=8) | 0/1 | 1 |
| qa_v1 | 1.000 [1.000, 1.000] (n=17) | 1.000 [1.000, 1.000] (n=20) | 0.702 [0.608, 0.767] (n=18) | 0/1 | 1 |
| all | 1.000 [1.000, 1.000] (n=25) | 0.984 [0.952, 1.000] (n=31) | 0.737 [0.663, 0.787] (n=26) | 0/2 | 2 |

## Latency (ms)

| config | n | GPU total p50 / p95 | GPU LLM p50 / p95 | CPU total p50 / p95 (estimate) |
|---|---:|---|---|---|
| A vector | 40 | 2170 / 6512 | 2110 / 6446 | 2217 / 6559 |
| B hybrid | 40 | 2216 / 5747 | 2153 / 5675 | 2263 / 5794 |
| C hybrid_rerank | 40 | 2411 / 4722 | 2300 / 4672 | 6662 / 8973 |

GPU: measured end to end in process (bypass_cache, RTX 5060 Laptop, qwen3.5:4b via Ollama). CPU: **estimate**, not measured: the GPU request with the embed and rerank stages replaced by their CPU p50 from docs/gpu-measurement.md; the LLM stays on the GPU.

## Tokens and cost

| config | requests | LLM calls | prompt tokens | completion tokens | cost USD |
|---|---:|---:|---:|---:|---:|
| A vector | 40 | 41 | 91472 | 6968 | 0.00 |
| B hybrid | 40 | 41 | 95186 | 6394 | 0.00 |
| C hybrid_rerank | 40 | 38 | 87256 | 5970 | 0.00 |

Local models cost $0 in the price table (ADR-0008); the judge is local too.

## Worst 5 (configuration C)

| item | expected | verdict | abstention | faithfulness | hit@5 | unsupported claims |
|---|---|---|---|---|---|---|
| qa_v1/q14 | answer | CITATION_FAILED | false_refusal | — | 1.0 |  |
| qa_v1/q16 | answer | NOT_ANSWERABLE | false_refusal | — | 1.0 |  |
| holdout/h05 | answer | NOT_ANSWERABLE | false_refusal | — | 1.0 |  |
| holdout/h06 | answer | NOT_ANSWERABLE | false_refusal | — | 0.0 |  |
| holdout/h07 | answer | NOT_ANSWERABLE | false_refusal | — | 0.0 |  |

## Number-word hint (holdout, C)

n=15; repair turns base 0, hint 0; verdict changes: none.
