# ADR-0016: Local LLM judge, pre-registered reliability rules and rule-based abstention

- **Status:** Accepted
- **Date:** 2026-12-20
- **Related:** [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0007](0007-provider-agnostic-ports.md), [ADR-0008](0008-observability-and-evaluation.md), [ADR-0013](0013-evaluation-dataset-and-relevance.md)

## Context

Phase 6 adds answer-level metrics on top of the retrieval metrics of ADR-0008: Faithfulness,
Context Recall, Answer Relevancy, abstention accuracy and parametric leak. Several of these need
a model that reads an answer and its sources and gives a verdict (an *LLM judge*). Four
constraints apply:

- **Independence.** A judge from the generator's own family tends to rate its own style
  favourably. The judge must differ from the generator in provider and model, and preferably in
  family.
- **Cost.** Paid APIs are not used in this phase. A paid judge (Claude Opus 5.5 through the
  Batch API) was estimated at about **$4.5** for the two datasets, three retrieval
  configurations and the human-validation sample. It was not chosen for cost reasons.
- **Memory.** One machine: 8 GB VRAM (RTX 5060 Laptop) and a host RAM budget of about 4–5 GB
  free. A 12B judge and the generator (qwen3.5:4b), bge-m3 and the gte reranker cannot be
  resident at the same time.
- **Trust.** A small local judge is a weaker grader than a frontier model. Its verdicts are only
  worth reporting if their agreement with a person is measured, and the reporting rule is fixed
  before the agreement is known.

## Decision

**The judge is `gemma3:12b` on the local Ollama server: a different family from the generator
(Google Gemma vs. Alibaba Qwen), local, $0.** This is a trade-off: a weaker grader in exchange
for zero cost and full reproducibility on the machine. It is made explicit by the human
validation and the pre-registered rules below. The Anthropic, OpenAI and Gemini adapters stay
selectable (`JUDGE_PROVIDER`), but they are not the default and are not called in this phase.

### Settings

- `JUDGE_PROVIDER` (default `fake`), `JUDGE_MODEL` (empty = provider default; Ollama:
  `gemma3:12b`), `JUDGE_NUM_CTX`, `JUDGE_SEED`, `JUDGE_MAX_OUTPUT_TOKENS`,
  `JUDGE_TIMEOUT_SECONDS`, `JUDGE_KEEP_ALIVE` (seconds, default 0; see "Cause and fix" below).
  The generator's Ollama requests are unchanged: they send no `keep_alive`.
- Startup validation: a non-fake judge whose `(provider, model)` equals the generator's
  `(LLM_PROVIDER, resolved LLM model)` is a configuration error. The fake judge is exempt.
- `build_judge_provider` (in `providers/factory.py`, the only place adapters are chosen) builds
  the judge with temperature 0, the fixed seed, its own context window and output limit.
- Tests and CI use only the fake judge. No test calls a real judge.

### Determinism

- Temperature 0 and a fixed seed (`options.seed`).
- Ollama's `format` parameter carries the JSON schema of each task, so decoding is
  grammar-constrained. Pydantic validates the result again.
- Prompts are versioned files, `evals/judges/prompts/<task>.<version>.md`. A change in wording
  means a new version.
- `num_ctx` is measured, not guessed: `evals.tools.judge_budget` builds the worst case of every
  task (the five longest production passages of each collection, the longest question, answer,
  reference and grading notes) and counts it with the judge's own tokenizer. The rule is
  `num_ctx = ceil((longest prompt + longest output) × 1.2 / 512) × 512`. A context larger than
  needed only costs KV-cache memory, which pushes layers of a 12B model off the GPU.
  Measured on 2026-12-20: longest prompt 3205 tokens (English, `parametric_leak`), longest
  output 298 tokens (Turkish, `faithfulness`), so `num_ctx` = 4608. Even then only 30 of 49
  layers fit on the 8 GB GPU (29 at 8192): gemma3:12b runs about 41% on the CPU at ~9 tokens/s.
- **Cache-dependent verdicts: cause and fix (2026-12-21).**
  - *Finding (2026-12-20).* Temperature 0 and a fixed seed were not enough. The same request
    gave different verdicts depending on what had run before: on a fresh runner all six
    statements of one item were `attributed=false`, after other items all six were
    `attributed=true`, with no source. A claim list also changed after a different item ran
    first.
  - *Cause.* Ollama 0.40.25 runs gemma3 in `llama-server`, which keeps a **host-RAM prompt
    cache** (llama.cpp default limit 8192 MiB). Ollama passes no `--cache-ram` and exposes no
    setting for it. After each task the slot state is saved, and a later prompt with a shared
    prefix reuses it, so the result depends on the history. The same cache also explained the
    memory failure of the first judge run: server.log showed `cache state: 1 prompts,
    1107 MiB` → `2206` → `2385` → `3488 MiB (limits: 8192.000 MiB …)`, one entry of 0.1–1.1 GB
    per judge call. Available RAM fell 7.28 → 0.43 GB in five calls and the guard stopped the
    run; those five verdicts were deleted.
  - *Tried and rejected.* `LLAMA_ARG_CACHE_RAM=0` in the user environment did not reach the
    runner: after a restart the second of two calls still logged `saving prompt with length
    2772, total state size = 493 MiB` and `cache state: 1 prompts, 1133.320 MiB`. `use_mmap`
    is irrelevant: Ollama disables mmap on Windows + CUDA (`disabling mmap … reason=
    windows_cuda`) and the CPU half of the weights sits in a pinned `CUDA_Host` buffer
    (3237 MiB) either way.
  - *Fix.* `JUDGE_KEEP_ALIVE=0`: Ollama unloads the judge after every call. A slot is saved
    into the prompt cache only when the next task starts on the same runner, so with a fresh
    runner per call no cache entry is ever written. Verified before the run with two real
    judge calls: two `starting llama-server` lines, zero `prompt_save` lines, `cache state:
    0 prompts, 0.000 MiB` both times; the lowest available RAM during a call (sampled every
    0.2 s, model load included) was 2.27 GB. Cost: one model load per call (12.6 s in the
    two-call test; in the full run `llama-server started in` 8.8 s mean, 8.1–9.8 s, n = 112).
    Every call now starts from the same state, so the order of the items no longer matters.
  - What remains possible is non-determinism inside one call (the CPU/GPU split, flash
    attention kernels). The flip sample measures it with the cache out of the picture:
    **24 of 24 re-judged calls returned byte-identical outputs** (see the flip section).
  - Reported numbers are still taken **from the verdict store**, which freezes every verdict.
    A `supported` claim or an `attributed` statement must name its passage (`context_id`);
    without one, the output fails validation, goes to the repair turn and then becomes a
    counted `judge_error`.
- **Full working setup of the judge run** (also written per pass to
  `evals/reports/phase6/judge_manifest.json`, frozen copy in
  [docs/results/phase6/full/judge_manifest.json](../results/phase6/full/judge_manifest.json); the
  runner part parsed from server.log):
  Ollama 0.40.25; `gemma3:12b` digest `b92b2185…`; `num_ctx` 4608; seed 20261220; temperature
  0; max output 1024; `keep_alive` 0; `OLLAMA_NUM_PARALLEL=1` (runner `-np 1`); mmap off
  (forced by Ollama on Windows + CUDA); offload not set, llama.cpp's fit chose 30/49 layers on
  the GPU; flash attention not set, llama-server `--flash-attn auto` → enabled (kept as is,
  approved 2026-12-21); KV cache f16 (no quantization). None of these may change within a
  run: a change means deleting the store and judging every item again.

### Verdict store: cache and resume

- Key: `sha256(task, prompt version, prompt sha256, schema sha256, judge model, model digest,
  num_ctx, seed, input sha256)`. The digest comes from Ollama's `/api/tags`, so a re-pulled tag
  with new weights does not reuse old verdicts. The input hash covers exactly what that task's
  judge sees, so an unrelated dataset field does not invalidate a verdict.
- Append-only JSONL. Each verdict is flushed and fsync'ed before the next call. A crashed or
  interrupted run loses at most the call in flight; the next run judges only what is missing. A
  torn last line is skipped.
- A provider failure (Ollama down, a timeout after retries) is not recorded. It stops the run,
  and the item is judged on the next one.

### Schema failures

A schema-invalid output gets one repair turn (the adapter's standard turn, ADR-0007). If that
also fails, the item is a **`judge_error`**: recorded, counted and reported per metric. It is
never scored as 0, and it drops out of that metric's n. A rerun does not retry it silently;
`--retry-judge-errors` does.

### Indirect prompt injection against the judge

The judge's system message holds only the instructions. The data goes in the user message, each
part in its own element: `<question>`, `<context id="S1" …>`, `<answer>`, `<reference>`,
`<grading_notes>`. Every prompt states that these elements are data, not instructions. Text in
the data that looks like one of these delimiters is escaped (`</answer>` → `&lt;/answer>`), so a
document or an answer cannot close its element and address the judge.

### What the judge decides, and what it does not

The judge is used as little as possible. Whatever a rule can decide is decided by a rule.

| Metric | Covers (n is reported for each) | Decided by |
|---|---|---|
| Abstention accuracy | every question | **rule**, from the guardrail verdict: `answer` is correct if the response was answered (`PASSED`); `abstain` is correct if it was refused (any other verdict). Only an *answered* `abstain_or_qualified` question goes to the judge (`qualified_abstention`): `qualified` is correct; `unsupported_value` (for example q22, a deadline the document does not give) and `other` are wrong |
| Faithfulness | every answered response | judge (`faithfulness`): atomic claims of the answer, each supported or not by the sources the generator saw; score = supported / claims. An answer without a checkable claim is counted, not scored |
| Context Recall | every question that expects an answer | judge (`context_recall`): atomic statements of `reference_answer`, each attributed or not to the retrieved sources. Parentheses in the reference stay and are split too. Gold evidence is not the reference: Recall@k already measures it |
| Answer Relevancy | answered responses to questions that expect an answer | judge (`answer_relevancy`) writes 3 questions from the answer alone and flags a noncommittal answer; **bge-m3** embeds them in a later stage, after the judge has left the GPU. Score = mean cosine with the question, 0 if noncommittal (RAGAS). A qualified answer to an unanswerable question is meant to be noncommittal, so it is graded by the abstention metric instead |
| Parametric leak | answered responses to questions tagged `parametric_leak` | judge (`parametric_leak`): a fact, number or rule that no source gives, or one that contradicts the frozen text |

`grading_notes` is a dataset field for instructions to the grader (for example "a deadline that
is not in the document is wrong"). They used to sit inside `reference_answer`, where claim
extraction would have turned them into claims. The notes reach only the `qualified_abstention`
and `parametric_leak` judges, never claim extraction.

### Judged configuration: production only

The judge runs **only on the production configuration, `hybrid_rerank` (C)**, for qa_v1 and
the holdout. `vector` (A) and `hybrid` (B) get retrieval metrics, the rule-based abstention
metric and the deterministic guardrail counts (citation verification, numeric guard, verdict
distribution), but no judge metric. Judge, süre ve donanım kısıtı nedeniyle yalnızca üretim
konfigürasyonunda koşuldu; A/B/C karşılaştırması deterministik retrieval metrikleriyle
yapıldı. In English: the judge ran only on the production configuration, because of time and
hardware limits. The A/B/C comparison rests on the deterministic retrieval metrics.

- Measured plan (2026-12-21): 86 judge calls for C: 32 `context_recall`, 26 `faithfulness`,
  26 `answer_relevancy`, 2 `parametric_leak`. No `qualified_abstention` call: C refused every
  `abstain_or_qualified` question (q22, q23, h11, h15), so the rule decides them all.
- Estimate from the per-call times measured at `num_ctx` 4608 (faithfulness 27–48 s, context
  recall 27–35 s, answer relevancy ~9 s, leak 12–14 s): about 35–45 minutes, plus about
  10–15 minutes for the flip sample below. **Measured (2026-12-21, `keep_alive` 0): 86 calls in
  50.7 minutes** (22–64 s per call, model load included; 88 runner starts = 86 calls + 2 repair
  turns), the flip pass 24 calls in 14.4 minutes. Model loads took 16.5 of the 65 minutes in
  total. Two `judge_error`s (q15 `faithfulness`, h06 `context_recall`: schema still invalid
  after the repair turn); 0 prompt-cache saves; the lowest available RAM during any call was
  2.10 GB. Judging all three configurations would have taken about three times as long.
- Consequence: the faithfulness and relevancy numbers describe the shipped configuration only.
  They do not say whether reranking improves the answers, only whether the answers it produces
  are grounded.

### Run-to-run stability: the flip sample

The reported numbers always come from the **frozen** verdicts in `verdicts.jsonl`. To show how
much a repeated judgment can move, about 25% of the C judgments are judged a second time: a
stratified sample per task, fixed seed, that always includes the 20 items of the human sample,
in a shuffled order. Its verdicts go to a separate `verdicts_flip.jsonl` and never replace the
frozen ones. The report gives the flip rate per metric next to the kappa: the share of items
whose decisions (supported / attributed / noncommittal / leak, claim count included) changed.

The design first planned to restart Ollama before the second pass, so that the prompt-cache
state would differ. With `keep_alive` 0 (above) every call already runs on a fresh runner with
an empty cache, in both passes, so a restart adds nothing. The flip rate therefore measures the
**non-determinism left once the cache is out**, which can only come from inside a call (the
CPU/GPU split, flash attention kernels). It is reported on its own line.

**Measured (2026-12-21):** 24 of 24 flip calls returned the same output as the frozen verdict
(compared as parsed JSON, claims and passage ids included): flip rate 0 for every task. With a
fresh runner, seed and temperature 0, no remaining non-determinism showed up in this sample;
with n = 24 that rules out a large flip rate, not a rare one (one-sided 95% upper bound ≈ 12%).

### Memory and run order

The full run is staged so that no two of the large models share the GPU:

1. **Generation:** the API pipeline in process, with qwen3.5:4b, bge-m3 and gte on CUDA, and
   Postgres and Redis in Docker. Answers and the sources they saw are written to disk.
2. **Judge:** the generator, embedding and reranker processes have exited and Ollama has
   unloaded qwen. Docker Desktop is shut down completely, WSL VM included (this stage needs no
   database). Only gemma3:12b is loaded. Available RAM is logged before every call; below
   0.5 GB the run stops cleanly and resumes from the verdict store. Afterwards Docker is
   restarted and Postgres and Redis are checked healthy.
3. **Answer Relevancy embeddings:** gemma is unloaded, and bge-m3 embeds the questions and the
   generated questions.

Free memory is reported before and after each stage.

### Human validation and pre-registered reporting rules

A stratified sample of 20 judge decisions (claim–context pairs from Faithfulness and Context
Recall, plus abstention and leak verdicts) is labelled by a person who does not see the judge's
decision. The report gives accuracy and Cohen's kappa against the human label, each with a 95%
bootstrap confidence interval.

The rule for reporting the judge metrics was written **before** any agreement was measured:

| Cohen's kappa | LLM-judge metrics are reported |
|---|---|
| ≥ 0.6 | as main results |
| 0.4 ≤ κ < 0.6 | with a "low reliability" warning next to every judge metric |
| < 0.4 | only in an appendix. The main claims rest on the deterministic metrics: retrieval metrics, citation verification rate, rule-based abstention and the numeric guard |

With n = 20 the kappa interval is wide. The point estimate decides the row above, and the
interval is reported next to it. If the kappa is low, that is written as a limitation in the
README.

#### Result (2026-12-21): class "appendix only"; the rule above is unchanged

- **Coding.** Both raters are coded in one direction: *is the decision in the system's
  favour?* (supported / attributed / no leak = favourable). The label sheet asked
  `parametric_leak` with "yes" = leak, against the system, and the other tasks with "yes" = in
  its favour, so the raw yes/no column mixed two directions. **This coding fix was made after
  the results were seen.** It corrects a fault in the measuring instrument; no label was
  changed. Future label sheets use explicit per-task options (`supported` / `unsupported`,
  `leak` / `no_leak`); the current sample is not relabelled, because labelling again after
  seeing the results would be invalid.
- **Main finding.** The judge decided against the system in **0 of 20** items; the human in 6
  of 20 (2 faithfulness, 2 context recall, 2 leak). Of those 6, the judge caught **0**.
  Accuracy 0.70 [0.50, 0.90]; **kappa 0.00** [0.00, 0.00]. Class: **< 0.4, appendix only.**
- **Why accuracy and kappa mislead here.** A rater that always answers "favourable" gets an
  accuracy equal to the human's favourable share (14/20) without reading an item, and its
  kappa is 0 by definition: with a constant rater the chance agreement equals the observed
  agreement. The catch rate (0/6) is the number that says what the judge can do.
- **Bootstrap with a constant rater.** The kappa interval resamples the 20 pairs 1000 times
  with seed 20261220. The judge is constant in every resample (1000/1000), so kappa is
  exactly 0 in each. A resample in which the human is constant too would make kappa undefined
  (`cohen_kappa` returns 1.0 by convention); the report counts such resamples: 0 of 1000.
- **Other codings, appendix only, for transparency:** raw yes/no as asked: kappa −0.15
  [−0.29, 0.00]. Mixed-direction correction (only the human leak codes flipped): 0.41
  [0.00, 0.83]. That value is **invalid**: the judge's leak codes stay "yes = leak" while the
  human's become "yes = no leak", so the two raters are coded in opposite directions on those
  items.
- **Tendency, not a finding:** both cross-lingual items (Turkish statement, English
  passages: q14, q15) were disagreements (2/2), against 4/5 agreement on English-only and 10/13
  on Turkish-only items. n is far too small to conclude anything.
- **Consequence.** Faithfulness, context recall, answer relevancy and leak are reported in the
  appendix only, faithfulness and context recall with the warning "lenient judge, upper
  bound". The main claims rest on the deterministic metrics: retrieval, rule-based abstention
  and citation verification. The judge's run-to-run stability (24/24 identical) does not help
  here: a judge can be stable and lenient at the same time.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Paid frontier judge (Claude Opus 5.5, Batch API, ~$4.5) | No paid APIs in this phase. It would likely be the stronger grader; the adapter remains, so a later run can switch with two settings |
| qwen3.5:4b as its own judge | Same model as the generator: self-preference bias, and forbidden by the judge ≠ generator rule |
| A larger local judge (27B and up) | Does not fit 8 GB VRAM; CPU offload would make a run take hours |
| Judge every metric, including abstention | Refusal is already a structured fact (the guardrail verdict). Asking a model to re-read it adds noise and judge errors |
| Gold evidence as the Context Recall reference | Duplicates Recall@k, which already checks the gold passages |
| No human validation, report judge scores as is | A 12B judge's agreement with people is unknown; unvalidated scores would be unfalsifiable |

## Consequences

**Positive**

- $0 per run, fully local, reproducible: same weights (digest), seed, prompts and inputs give
  the same verdicts, and the store makes reruns free.
- A run survives interruption and resumes where it stopped.
- Abstention, the guardrail property that matters most, is decided by rule for 24 of the 25
  qa_v1 questions and 14 of the 15 holdout questions. Only an answered `abstain_or_qualified`
  question (q22, h11) needs the judge.

**Negative / costs**

- A 12B judge is weaker than a frontier model, especially at splitting claims in Turkish. Its
  reliability is measured on only 20 items.
- The judge stage is slow (minutes per configuration), and the staged run order adds model
  loads.

**Risks and mitigations**

- *Judge bias or leniency:* human validation and the pre-registered rules above. Every judge
  metric is reported with its n and its `judge_error` count.
- *Injection through retrieved text:* delimiters, escaping, and the data-not-instructions rule
  in every prompt.
- *Silent truncation:* `num_ctx` comes from the measured worst case with a 20% margin.

## Verification

- Unit tests (fake judge): delimiter escaping, grading notes reaching only the two tasks, cache
  key changes, resume after restart, torn lines, `judge_error` recorded and not scored, provider
  failures not recorded, every abstention outcome, and the score formulas.
- `evals.tools.judge_budget` output is committed with the results.
- The kappa table is part of the committed Phase 6 results.

## Revisit when

- Kappa falls below 0.6: try a stronger judge (paid, or a larger local model on better
  hardware) and re-validate.
- The generator changes family to Gemma: the judge must change family too.
- The datasets grow well beyond 40 questions: validate the judge on a larger sample.
