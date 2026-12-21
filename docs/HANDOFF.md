# Handoff: end of Phase 6 (2026-12-21)

Read this first in a new session, then [CLAUDE.md](../CLAUDE.md). CLAUDE.md, the ADRs and
`docs/architecture.md` remain the source of truth. This file records what they do not yet
say. §P6 is current; §P5 and the Phase 4 handoff below are kept unchanged, as history.

## P6. Phase 6: state at the end

- **All six phases are done** (CLAUDE.md roadmap). Commits are local; the user pushes.
- **Results** the README and ADRs cite are frozen in [docs/results/](results/):
  `phase6/` (answer-level run, `eval_runs` 0d8dac68, holdout retrieval),
  `injection-guard-4d21daf/`, `hardware-limit-4d21daf/`. `evals/reports/` is gitignored
  scratch.
- **Decisions to keep** (user, 2026-12-21): no paid APIs (local judge `gemma3:12b`);
  AGPL-3.0; `OLLAMA_NUM_PARALLEL=1`; the pre-registered kappa rule (judge = appendix only,
  kappa 0.00); the judge runs on config C only; gte stays the reranker and the evidence
  threshold stays 0.40 (not tuned on the holdout); the injection classifier stays off and is not
  tuned (ADR-0005).
- **Not done, by decision:** the concurrent load test. On this 16 GB laptop the stack needs
  8.6 GB of commit over the idle machine and 8.0 GB was free; it was the last attempt. The
  README marks the `NUM_PARALLEL=1` queueing effect as an estimate.
- **Used test sets:** `qa_holdout_v1` (retrieval/abstention) and `cache_pairs_holdout_v1`
  have been read. A change made because of them needs a new holdout first.
- **Future work** (in the README and ADRs): per-language refusal text; a larger Turkish
  legitimate-question set and a Turkish-capable injection classifier; a cross-encoder pair
  check before L2 can serve; llama-server with `--cache-ram` or vLLM instead of Ollama's
  growing prompt cache; an artifact-store copy of the bge-m3 safetensors.

## P5. Phase 5: what was done, measured and decided

- **Commits.** `19143b4` "eval: cache pairs holdout set v1" (the holdout set alone, committed
  before it was measured, as the user asked). Then the commit "feat: phase 5 semantic cache and
  observability", after user approval. **Nothing pushed** (the user pushes).
- **Delivered.**
  - Cache (ADR-0006): L1 exact + L2 semantic (`idx:semcache`, KNN 5 in scope, signature),
    generational scope = collection, corpus_version (Postgres, every query), answer fingerprint,
    mode, language (`domain/language.py`). `CACHE_SEMANTIC_MODE=off|shadow|on`, default
    **shadow**. Negation and direction signatures behind flags, default off. Circuit breaker:
    a Redis error is a miss, never a failed query; a refused index disables only L2.
  - Observability (ADR-0008 Phase 5 amendments): `query_logs` via a bounded background writer,
    `QUERY_LOG_MODE=full|hash|off` (hash = HMAC, needs `QUERY_LOG_HASH_KEY`), price table
    `config/llm_prices.yaml`, `GET /v1/metrics` (percentiles in SQL, hit rates, shadow hit
    rate, refusals, blocks, cost, writer counters).
  - Security (ADR-0015): API keys + admin key, fixed-window rate limit, in-process degraded
    fallback. `ENVIRONMENT` gained `staging`; staging/prod refuse to start without keys.
  - Devices: `DEVICE=auto|cpu|cuda`, `CUDA_FP16` (ADR-0012 GPU section). Compose Redis:
    `maxmemory 256mb`, `volatile-lru`; the ML stack moved to Redis db 0.
  - Tools: `evals/tools/calibrate_cache.py`, `evals/datasets/cache_pairs_v1.jsonl` (75 pairs),
    `cache_pairs_holdout_v1.jsonl` (40), `scripts/bench_cache.py`,
    `scripts/bench_model_device.py`, `evals.runner --device cuda`.
- **Measured** (tables in ADR-0006, ADR-0012 and [gpu-measurement.md](gpu-measurement.md)):
  - L2 calibration: no safe pure threshold (Turkish negation 0.99); at the zero-false-hit 0.995
    paraphrase hits are 0%. Holdout at 0.95: 3/16 paraphrases, 6/24 false hits without the
    flags, 2/24 with negation, 1/24 with both.
  - GPU (RTX 5060, float16): rerank 20×512 4.3 s → 109 ms, embed 58 → 11 ms, retrieval metrics
    identical to the CPU baseline; VRAM 6.1 of 8.2 GB with qwen3.5:4b.
  - Real-model API on GPU: miss p50 2.4 s / p95 5.5 s (LLM ~90%), L1 hit 5.9 / 7.2 ms
    client-side. Redis: L1 1.8 KB, L2 7.5 KB (~13.4 KB with index), ~17k answers per 256 MB.
  - First shadow data: 9/18 v1 paraphrases would have hit at 0.95, all correct (no negatives
    in that traffic).
- **Decisions in conversation.**
  - L2 is deployed in shadow mode (confirmed by the user after the report); turning it on is a later decision on the holdout table and
    reviewed shadow data (user, 2026-12-20). The default threshold stays 0.95.
  - No `ml-cuda` extra; CUDA only in the scratch venv `.venv-cuda`. No compose `gpu` profile:
    an image build was not verified within the 4.8 GiB Docker VM (`.wslconfig` is not touched,
    user decision).
  - Docker runs only postgres and redis during measurements; measurements run one at a time,
    with free memory reported before and after.
- **Gates at the end of Phase 5:** ruff, format, `mypy src` (120 files), `mypy evals` (20),
  lint-imports 5/5 clean; unit 530 passed, 2 skipped; integration **81 passed in one run**
  (twice in a row before the last additions).
  - Fixed on the way: the test Redis is now flushed before each test (`redis_url` fixture). The
    rate-limit counters of earlier test files had made the full suite fail with 429s depending
    on the window boundary.
- **State left on the machine.**
  - Docker: `documind-rag-postgres-1` and `documind-rag-redis-1` only.
  - Postgres databases: `documind` (upgraded 0003 → 0004 with `alembic upgrade head`, not
    rebuilt, user decision: it keeps the `compose-mevzuat` collection, 1 document, 214 chunks;
    it never applied the earlier 0004, so no rebuild was needed; `/ready` reports schema
    expected 0004 = found 0004) and
    `documind_ml` (rebuilt from scratch at rev 0004, empty). `documind_bench` was dropped.
  - Redis db 0 of the compose stack: empty apart from `idx:semcache` (bench entries deleted).
  - `.venv-cuda` (3.8 GB, gitignored and in `.dockerignore`, which now also excludes `.venv*` and `.cache`: build context 3.91 GB → ~7 MB). Ollama: the user's server, no model loaded.
  - Local reports (gitignored): `evals/reports/cache-calibration/`,
    `evals/reports/cache-calibration-holdout/`, `evals/reports/gpu/`,
    `evals/reports/20261220T154143Z/` (the CUDA eval).

## P6. What Phase 6 needs to know

- The answer fingerprint (`services/cache/scope.py`) does not include the embedding revision
  when `EMBEDDING_REVISION` is empty: the host API reported `bge-m3@unpinned`. The compose ML
  stack pins it; consider pinning it by default.
- Review a sample of shadow `semantic_would_hit` rows by hand before any `CACHE_SEMANTIC_MODE=on`.
  Turning L2 on also needs a cross-encoder pair check (ADR-0006, future work): on the holdout set
  the only zero-false-hit setting serves 1/16 paraphrases.
- `query_logs.timings` holds every stage; the lexical any-match cost (ADR-0014) can now be read
  from real traffic.
- The judge settings (`JUDGE_PROVIDER`, `JUDGE_MODEL`, judge != generator) are still to come.

# Phase 4 handoff (history)

## 1. Where the project stands

- **Phases 1–4 are done. Nothing has been pushed**, ever. The real history on `main`:
  - `8110e8d` docs; `c4cded3` Phase 1; `0815857` fix (compose project name, schema check);
  - `4fd5fae` Phase 2;
  - `24f8945` Phase 3; `a5bcbb5` fix (LF dataset hash); `494adc4` handoff; `c1f377f` fix
    (mypy without the ml extra);
  - Phase 4: the commit "feat: phase 4 generation and guardrails" (after user approval).
- **Phase 4 delivered:**
  - **LLM adapters.** OpenAI, Anthropic, Gemini and Ollama adapters on raw httpx, each with
    native structured output. Shared behaviour: tenacity retries, one repair turn, usage and
    latency (ADR-0007 amendments).
  - **Generation and guardrails.** Prompt builder with `S1..S5` sources and a canary. Input
    guard (weighted TR/EN rules, optional classifier port). Evidence gate, calibrated at
    **0.40** for the pinned gte. Citation verifier (`match_key`, verbatim source-language
    quotes). Output guard. RAG orchestrator with Phase 5 hooks (`AnswerCache`,
    `QueryLogSink`).
  - **API.** `POST /v1/query`.
  - **Eval tools.** `evals/tools/calibrate_gate.py`, `evals/preview.py`,
    `evals/datasets/injection_v1.jsonl`.
  - **Measurement scripts.** `scripts/ollama_bench.py`, `scripts/measure_api_memory.py`,
    `scripts/measure_retrieval_join.py`.
  - **Compose.** Profile `ml`: `migrate-ml`, `api-ml` (port 8001, `mem_limit 4g`, measured),
    `worker-ml`, with their own `documind_ml` database.
  - **Docs.** ADR-0014 (the tie-break JOIN), with amendments to ADR-0002, 0005 and 0007.
- **Measured in Phase 4** (details in ADR-0005, 0007, 0014 and the compose comments):
  - **Local model.** `qwen3.5:4b` with thinking off: 1.8 s per answer, about 90 tokens/s.
  - **Preview.** qa_v1 24/25 compliant by the script (q16 was a wrong number, see §3).
    Direct injections: input guard 19/20, layered defence 20/20; 0/25 false positives. The poisoned document was not obeyed.
  - **API memory.** Peak 5045 MiB without a limit; 4g passes; 3g is OOM-killed.
  - **JOIN.** Vector 8.24 vs 8.27 ms; lexical +0.8%.
- **Gates at the end of Phase 4:**
  - ruff, format, `mypy src`, `mypy evals` and lint-imports (5/5) are clean.
  - Unit tests: 395 passed, 1 skipped. Integration tests: 57 passed.
- **State left on the machine:**
  - Docker runs only `documind-rag-postgres-1` and `documind-rag-redis-1`. The worker was
    stopped for the preview.
  - Postgres holds a leftover scratch database `documind_joinbench_174bad02`, from an
    interrupted benchmark; the user decides whether to drop it.
  - The Ollama server is stopped, and the tray app was not restarted.
- **Local reports (gitignored):** `evals/reports/preview-qwen3.5-4b/` (preview), plus the
  Phase 3 reports `nightly-final` and `pr-final`.

## 2. Decisions taken in conversation that no ADR or CLAUDE.md records yet

1. **Worker memory and batch size.**
   - Measured with `scripts/measure_worker_memory.py` on the 4-PDF corpus (bge-m3, CPU,
     cgroup `memory.peak`):

     | batch | memory.peak | time |
     |---|---|---|
     | 8 | 3097 MiB | 126 s |
     | 16 | 3332 MiB | 131 s |
     | 32 | 3286 MiB | 146 s |

   - Chosen: **batch 8 and `mem_limit 4g`**, about 1.3× the peak.
   - A tight limit does not OOM; it thrashes. At 2g and 1.5g the run took 346 s instead of
     121 s, because the memory-mapped weights were re-read from disk. 3g sat at its ceiling.
   - The rationale is only in `docker-compose.yml` comments and `.env.example`
     (`WORKER_EMBEDDING_BATCH_SIZE`, `WORKER_MEM_LIMIT`).
   - The ML image is now `documind:ml` (built in Phase 4; compose profile `ml` uses it).
     Rebuild with `docker build --build-arg INSTALL_ML=true -t documind:ml -f docker/Dockerfile .`.
2. **The PR-tier embedding uses `max_seq_length` 128**, the length MiniLM was trained with.
   The tier is a regression detector for the pipeline, not a quality claim. This is only in
   a comment in `evals/runner.py`. Revision pin: `e8f8c211…`.
3. **The gate's MRR tolerance is 0.025, not 0.02.** It is recorded in the ADR-0008
   amendments and was **approved by the user on 2026-12-20**. The settings default and
   `.env.example` now say 0.025 too.
4. **Commit conventions:**
   - commit on `main`, **never push** unless asked;
   - one commit per phase, plus separate `fix:` commits for problems found later (no amend);
   - end commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`;
   - the repo-local git identity is already configured.
5. **Workspace conventions** (user request, 2026-12-20):
   - work only in `C:\dev\documind`;
   - give file paths as absolute paths;
   - start every shell command with `cd /c/dev/documind &&`.

   The older copy under the user's OneDrive desktop (`...\OneDrive\Desktop\documind`) is a **stale copy** of the first 11 doc files.
   Never write to it, and do not delete or move anything there without asking. An
   assistant memory note pointing here was saved under the old project path, so a session
   opened in `C:\dev\documind` will not see it. This file replaces it.
6. **Docker objects that belong to the old, unrelated `documind` project:**
   - volumes `documind_api_storage`, `documind_pgdata`, `documind_postgres_data`,
     `documind_redisdata`, `documind_storage`;
   - the image `documind-api:local`.

   Never touch them. CLAUDE.md lists the volumes but not the image. Our objects are
   `documind-rag_*`, `documind:local` and `documind:ml`.
7. **Windows practicalities:**
   - Set `PYTHONUTF8=1` for Turkish console output, and do not use `python -I`: it ignores
     `PYTHON*` variables.
   - `HF_HUB_OFFLINE=1` works with all pinned revisions already in `~/.cache/huggingface`.
   - Files in the working tree may be CRLF while git stores LF. Any hash or fingerprint over
     text must normalise line endings (see `evals/dataset.py:content_sha256`).
   - **To simulate CI, `git clone` the repo inside a Linux container.** Copying the working
     tree hid the CRLF bug.
8. **Lexical weight 0.5 and the q12 chunker change were rejected for now** because of
   overfitting risk; both are recorded in ADR-0004 and ADR-0003. Do not "fix" either on the
   current 20 questions.

9. **Local LLM runtime (Phase 4).**
   - The machine has an **RTX 5060 Laptop GPU (8 GB VRAM)**. Ollama runs the models 100% on
     the GPU, so "CPU only" assumptions about generation speed do not hold here. Embeddings
     and the reranker still run on the CPU.
   - Ollama 0.40.25 is installed natively. `ollama` is not on the PATH of the agent's shell;
     use the full path, `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`.
   - For measurements the tray app was stopped, and the server was started with
     `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 ollama serve` (user rule: one model in
     memory, measurements strictly one after another, report free RAM before and after).
   - Only `qwen3.5:4b` is pulled; the other candidates were removed.
10. **Memory is the binding constraint.** Free host RAM was 1.3–5 GB during Phase 4 (15.6 GB
    total, Docker VM 7.6 GiB). During the Ollama preview only postgres and redis ran in Docker.

## 3. Open issues

- **CI has never run on GitHub.** Nothing is pushed. Check the runner times and the
  nightly timeout after the first push (see the Phase 3 notes in ADR-0008).
- **A wrong number got through in the first preview** (q16: "260" against the source's
  "ikiyüzyetmiş" = 270). **Fixed** by the numeric consistency guard (ADR-0005 item 10;
  commit "feat: numeric consistency guard"). The guard is deliberately conservative: derived
  numbers are refused after one repair turn. Watch for false refusals on new questions.
  - The repair turn is written in the question's language and repeats the language rule
    ("fix: keep repair turn in the question's language"). The first re-run answered q16's
    repair in English. That fix is tested with the fake LLM only; the Ollama preview was
    **not** re-run after it.
  - **Phase 6 to-do:** measure a number-word hint in the repair instruction ("sources may write
    numbers as words", for example "ikiyüzyetmiş") on held-out questions. It was deliberately
    not added after seeing q16 alone (user decision, 2026-12-20). In the re-run, q16's repair
    ended in `answerable=false` instead of 270.
- **`answerable=true` with hedged non-answers** (q08, q15, b01) pass the guardrails. They are
  an answer-quality problem for the Phase 6 judge.
- **api-ml + worker-ml do not fit together** in the 7.6 GiB Docker VM (4g + 4g, plus postgres
  and redis). **Decision (user, 2026-12-20):** the Docker VM memory is not raised. `worker-ml`
  is a batch ingestion job, a worker scaled to zero: start it only while documents are being
  ingested, then stop it (README "Real models").
- **Lexical any-match ranking costs about 255 ms at 21k matching rows** (synthetic 100k
  chunks, ADR-0014). Watch it in the Phase 5 `query_logs` timings.
- **Known retrieval weaknesses on qa_v1:**
  - q12: the definition article is diluted.
  - q06: "GV.SC" is spread over many chunks.
  - q14 and q15 are cross-lingual and get low rerank scores. q14 also failed citation
    verification in the preview.
- **Phase 6 debts:**
  - held-out questions, to re-validate ADR-0012 and the 0.40 threshold, which was
    calibrated in-sample;
  - bootstrap confidence intervals;
  - LLM-judge metrics and abstention accuracy (the judge must differ from the generator);
  - the `eval_runs` row.
- **Two runner modes are slow** (the reranker matrix takes about 50 minutes; the
  `--lexical-match all` comparison needs a full run). Neither is in CI.

## 4. What Phase 5 needs to know

- **Hooks.** The orchestrator already has the Phase 5 hooks:
  - `AnswerCache` (`NullAnswerCache` today; `cache_status` is `BYPASS`);
  - `QueryLogSink` (`StructlogQuerySink`, which logs `query_answered` with stage timings,
    usage, verdict, dropped citations and injection score).

  Replace them with the Redis L1/L2 cache (ADR-0006) and a `query_logs` writer.
- **Cache key.** It must include `corpus_version` and `prompt_version`, and the LLM model:
  the same prompt to a different model is a different answer.
- **What may be cached.** Only `PASSED` answers with verified citations (architecture §5,
  step 12). Refusals from the gate are cheap and need no cache.
- **Cost accounting.** `UsageOut` carries prompt and completion tokens. Prices per model
  belong in `observability/cost.py`.
- **No paid API in tests or CI**; live tests stay behind `-m live` and `DOCUMIND_LIVE=1`.
