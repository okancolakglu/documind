> **In a new session, read [docs/HANDOFF.md](docs/HANDOFF.md) first.**

# CLAUDE.md — DocuMind

DocuMind is a production-grade **Hybrid RAG + Guardrails + Automated Evaluation** platform for
enterprise document analysis. It is not an LLM wrapper: every architectural decision is recorded
in an ADR and must be defensible.

---

## 1. Working rules (read every session)

1. **This file is the single source of truth for every session.** No code may contradict
   [docs/architecture.md](docs/architecture.md) or the ADRs in [docs/adr/](docs/adr/).
   If a decision needs to change, **write a new ADR first** (copy
   [docs/adr/0000-template.md](docs/adr/0000-template.md)), mark the old one as
   `Superseded by ADR-XXXX`, then change the code.
2. **Work proceeds phase by phase** (see the roadmap below). The next phase does not start until
   the current phase's "done" criteria are met: **tests green, lint clean** (ruff, ruff format,
   mypy strict, import-linter). When a phase is finished, tick its checkbox in this file.
3. **Paid LLM APIs are never called in tests or CI.** Use the `fake` providers
   (`providers/llm/fake.py`, fake embeddings/reranker where appropriate).
4. **No business logic in routers.** Routers parse input, call one service/orchestrator method,
   and map the result to a response schema. Functions are small, fully typed and as pure as
   possible; I/O lives at the edges (repositories, providers).
5. **After every step, give the user short "Why?" notes in Turkish**: which decision was made,
   what the alternative was, and what it costs. These notes are for the jury and for interview
   defence.
6. **Language:** code, comments, docstrings, commit messages and documentation are in
   **English**. Explanations addressed to the user are in **Turkish**.
7. **Migrations.** A pushed migration is never changed; write a new migration instead. If an
   unpushed migration is changed locally, every database that has applied it is rebuilt from
   scratch (drop + `alembic upgrade head`); hand-written DDL against a database is forbidden.
   Ask the user first if a rebuild would lose data.
8. **Measurements** (learned in Phase 6, on a 16 GB laptop):
   - Do not start a measurement with less than 3 GB available RAM; report RAM (and VRAM, and
     the Windows commit charge used / limit) before and after every step.
   - Run `scripts/ram_watchdog.py` (floor 0.5 GB available, commit headroom 1 GB) around every
     run that loads models, listing only the processes you started; stop them by PID only.
     Commit can run out while RAM is still available (measured: 24.24 / 24.21 GB with 1.04 GB
     free), and Ollama's `llama-server` grows ~225 MiB of host RAM per RAG query.
   - Thresholds and floors are never relaxed, and a run that trips a guard is not retried,
     without asking the user. System-level actions (dropping caches, page file, VM memory)
     are the user's decision.
   - Large models one after another, never side by side (`OLLAMA_NUM_PARALLEL=1`, one model
     loaded). Results that the docs cite are frozen under `docs/results/` (`evals/reports/` is
     gitignored).
9. **The holdout set is used once.** `qa_holdout_v1` has been run and read (Phase 6), so it no
   longer gives an unbiased estimate for a decision taken after that. A retrieval or threshold
   change made because of its results needs a new holdout (`qa_holdout_v2`) written before the
   change is measured. Never tune on a test set (reranker, threshold, classifier, regex rules);
   report the result instead.

### Definition of done (applies to every phase)

- `uv run ruff check .` and `uv run ruff format --check .` pass
- `uv run mypy src`, `uv run mypy evals` and `uv run mypy --platform linux src evals` pass
  (strict; CI runs on Linux and also checks `--platform win32`). Platform-specific code is
  split with `if sys.platform == "win32": ... else: ...` so mypy checks each branch on its
  platform; no `type: ignore` for it
- `uv run lint-imports` passes
- `uv run pytest -m "not integration"` and `uv run pytest -m integration` are green
- New behaviour has tests; no paid API calls anywhere in the test suite
- Docs/ADRs are updated if anything architectural changed

---

## 2. Tech stack (fixed)

| Area | Choice |
|---|---|
| Language / packaging | Python 3.12+, **uv** |
| API | FastAPI (async) |
| Config / DTOs | Pydantic v2 + pydantic-settings |
| Persistence | SQLAlchemy 2.0 async (asyncpg) + Alembic |
| Database | PostgreSQL 17 + pgvector >= 0.8 (HNSW) + tsvector/GIN |
| Cache | Redis 8 (RediSearch vector index for the semantic cache) |
| ML | sentence-transformers (embeddings + cross-encoder reranker) |
| Logging | structlog (JSON) |
| UI | Streamlit |
| Runtime | Docker Compose |
| Tests | pytest, pytest-asyncio, testcontainers |
| Quality | ruff, mypy (strict), import-linter |
| CI | GitHub Actions |

**Defaults**

- Embedding model: `BAAI/bge-m3` (dim **1024**)
- Reranker: `Alibaba-NLP/gte-multilingual-reranker-base`, revision pinned, 20 candidates,
  `max_length` 512 ([ADR-0012](docs/adr/0012-reranker-model-and-budget.md); was
  `BAAI/bge-reranker-v2-m3`)
- Postgres text-search config is **per collection**: `simple` | `turkish` | `english`
- LLM: **Ollama** in development; **OpenAI or Anthropic** for eval/demo
- The **judge model is always different from the generator model**
- Evidence threshold **0.40**, calibrated for the pinned reranker identity (`EVIDENCE_THRESHOLD_CALIBRATED_FOR`); changing the reranker model or revision means re-calibrating (`evals.tools.calibrate_gate`). The API warns at startup on a mismatch
- Local LLM: `qwen3.5:4b` via native Ollama on the host, `OLLAMA_THINK=false` (ADR-0007)

Not used, by decision (see [ADR-0007](docs/adr/0007-provider-agnostic-ports.md)): LiteLLM, LangChain.

---

## 3. Repository layout (Clean Architecture)

```
src/documind/
  main.py                      # app factory + lifespan
  core/                        # config.py, logging.py, errors.py
  domain/                      # entities.py, ports.py — pure Python
  api/                         # deps.py, middleware.py, errors.py, routers/
  schemas/                     # Pydantic DTOs
  models/                      # SQLAlchemy ORM models
  db/                          # session.py
  repositories/                # ALL SQL lives here
  services/
    ingestion/                 # parsers/, chunker.py, pipeline.py
    retrieval/                 # vector.py, lexical.py, fusion.py, hybrid.py
    generation/                # prompt_builder.py, answer_service.py
    guardrails/                # input_guard.py, output_guard.py, citation_verifier.py
    cache/                     # exact_cache.py, semantic_cache.py
    rag_orchestrator.py
  providers/
    llm/                       # openai, anthropic, gemini, ollama, fake
    embeddings/
    reranker/
    storage/
    factory.py                 # the ONLY place concrete adapters are chosen
  workers/
    ingestion_worker.py
  observability/               # stopwatch.py, cost.py
  ui/                          # Streamlit app: HTTP client of the API only (import-linter)
evals/
  datasets/corpus/
  datasets/qa_v1.jsonl
  metrics/
  judges/prompts/
  baselines/retrieval_baseline.json         # nightly tier (production models)
  baselines/retrieval_baseline.minilm.json  # PR tier
  runner.py
  gate.py                                   # baseline check / write (ADR-0008)
  reports/                     # gitignored
migrations/                    # Alembic
tests/unit/
tests/integration/
docker/
.github/workflows/
docs/adr/
```

### Dependency rules (enforced in CI by import-linter)

- `documind.domain` imports **nothing** from fastapi, sqlalchemy, redis, asyncpg, and **no other
  documind layer**.
- `documind.services` does not import fastapi, `documind.api` or `documind.workers`.
- `documind.repositories` does not import `documind.services`, `documind.api`,
  `documind.providers` or `documind.workers`.
- `documind.providers` does not import `documind.api`, `documind.services`,
  `documind.repositories` or `documind.workers`.
- Concrete adapters are selected **only** in `providers/factory.py`, based on settings.
  Everything else depends on the Protocols in `domain/ports.py`.

---

## 4. Architecture decisions (summary)

Full details: [docs/architecture.md](docs/architecture.md) and the ADRs.

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-postgres-ingestion-queue.md) | Ingestion queue = Postgres `ingestion_jobs` + `FOR UPDATE SKIP LOCKED` worker, document + job in one transaction, lease + heartbeat, separate reclaim with poison pill, `locked_by` fencing, exponential backoff with jitter |
| [0002](docs/adr/0002-atomic-chunk-swap.md) | Embeddings computed outside the transaction, then one short transaction (document locked first, job fenced, stale-sha guard) swaps chunks, sets READY, bumps `corpus_version` |
| [0003](docs/adr/0003-structure-aware-chunking.md) | Structure-aware recursive chunking (~450 tokens, ~15% overlap) with contextual chunk headers |
| [0004](docs/adr/0004-hybrid-retrieval-rrf-rerank.md) | Vector top-50 + lexical top-50 (any-match) concurrently on two sessions, RRF k=60, rerank, top-5; stable tie-breaks (document hash, chunk index, list order). Top-30 superseded by 0012 |
| [0005](docs/adr/0005-hallucination-defense-and-guardrails.md) | Evidence gate (rerank score >= 0.40, calibrated for the pinned gte; vector/hybrid only check a candidate exists), `answerable` flag, citation verification (verbatim source-language quotes, `match_key` + partial_ratio >= 90); weighted TR/EN input guard (optional classifier, off by default: blocks 3/25 legitimate Turkish questions, measured), output guard (canary leak check, numeric consistency: every answer number must be in a cited chunk as digits or words, one repair turn, else `NUMERIC_MISMATCH`); `S1..S5` delimited sources |
| [0006](docs/adr/0006-generational-semantic-cache.md) | L1 exact + L2 semantic cache with generational keys (collection, corpus_version, answer fingerprint of models + prompt, mode, language); nothing deleted, old entries expire. L2: KNN 5 in scope, similarity >= 0.95 + number/date signature (negation, direction behind flags). **L2 ships in shadow mode** (`CACHE_SEMANTIC_MODE`): Turkish negation suffixes reach cosine 0.99, at the zero-false-hit 0.995 paraphrase hits are 0%; turning it on depends on the holdout set and shadow data. Redis db 0 only; 256mb volatile-lru ≈ 17k answers |
| [0007](docs/adr/0007-provider-agnostic-ports.md) | Protocol ports with vendor-native structured output; no LiteLLM/LangChain. Phase 4: raw httpx adapters, tenacity retries (429/5xx/529), one repair turn then `LLMSchemaError`; local default `qwen3.5:4b`, thinking off (measured) |
| [0008](docs/adr/0008-observability-and-evaluation.md) | structlog + `query_logs` stage timings/cost; ablation eval A/B/C with a deterministic two-tier retrieval gate: PR = MiniLM A/B, nightly = production models A/B/C; fail on Hit@5 drop >= 0.04 or MRR drop > 0.025, or a changed setup fingerprint. Phase 5: bounded background writer (batch 50 / 1 s, drops counted), `QUERY_LOG_MODE` full/hash/off (HMAC), price table (local 0, unknown paid model NULL), `/v1/metrics` P50/P95/P99 in SQL (`percentile_cont`) |
| [0009](docs/adr/0009-readiness-checks-schema-version.md) | `/ready` also checks that `alembic_version` equals the code's Alembic head; mismatch or missing → 503. The worker runs the same check at startup and exits 1 on mismatch |
| [0010](docs/adr/0010-upload-validation-and-streaming.md) | Uploads streamed through python-multipart: size enforced while reading (reverse proxy = 1st line, app = 2nd), magic bytes + extension + MIME must agree, NFC file names; same bytes → existing doc 200, same name → new version |
| [0011](docs/adr/0011-turkish-case-folding.md) | Lexical text is case-folded in the app (`fold_case`, Turkish I/ı İ/i rules) into `search_text`; `tsv` is built from it and queries use the same fold. Measured: Postgres maps "IŞIK" → "işik" |
| [0012](docs/adr/0012-reranker-model-and-budget.md) | Reranker = gte-multilingual-reranker-base (native code, pinned), 20 candidates, max_length 512, float32 on CPU; chosen from a 3-model × N × max_length matrix (selection bias noted, re-validated in Phase 6). GPU (Phase 5): float16 on CUDA, rerank 4.3 s → 109 ms, metrics identical. Every HF model pinned to a full commit SHA (bge-m3 `9a0624b` = the safetensors actually loaded; tested) |
| [0013](docs/adr/0013-evaluation-dataset-and-relevance.md) | Frozen, committed corpus (4 PDFs, SHA-256); relevance = same document + overlapping physical pages + fuzzy evidence match; `gold_match` any/all, coverage nDCG, `expected_behavior` answer/abstain/abstain_or_qualified |
| [0014](docs/adr/0014-retrieval-tie-break-join.md) | Retrieval JOINs `documents` by primary key for the stable tie-break key `content_sha256` (never a status filter); measured at 100k chunks: vector no difference, lexical +0.8% |
| [0015](docs/adr/0015-api-keys-and-rate-limiting.md) | `X-API-Key` (constant-time), admin key for `/v1/metrics` and for `bypass_cache` (403 otherwise); empty keys = auth off with a warning in dev/test, staging/prod refuse to start; Redis fixed-window limit (`MULTI/EXEC` INCR + EXPIRE NX), 429 + Retry-After; in-process fallback limiter when Redis is down (`X-RateLimit-Mode: degraded`, cost protection); /health, /ready exempt |
| [0016](docs/adr/0016-local-llm-judge.md) | Judge = local `gemma3:12b` (Ollama, different family from the qwen generator, $0; paid judge ~$4.5 not chosen, trade-off); judge ≠ generator enforced, fake judge in tests/CI; temperature 0 + seed + JSON-schema `format`, versioned prompts, measured `num_ctx`; resumable fsync'ed verdict store keyed by prompt version/sha + model digest + num_ctx + input hash; one repair turn then `judge_error` (counted, never 0); data in delimiters; abstention by rule except answered `abstain_or_qualified`; `grading_notes` only for abstention/leak; kappa ≥ 0.6 main, 0.4–0.6 warning, < 0.4 appendix only (pre-registered); `JUDGE_KEEP_ALIVE=0` (llama-server's host-RAM prompt cache made verdicts order-dependent and exhausted RAM). Result: judge 0/20 against the system, kappa 0.00 → judge metrics appendix only, upper bounds |

---

## 5. Commands

```bash
uv sync                                # install deps (incl. dev group)
uv run ruff check .                    # lint
uv run ruff format .                   # format (use --check in CI)
uv run mypy src                        # strict type check
uv run lint-imports                    # architecture contracts
uv run pytest -m "not integration"     # unit tests (no Docker)
uv run pytest -m integration           # integration tests (testcontainers: Postgres, Redis)
uv run python scripts/download_corpus.py   # verify / refresh the frozen eval corpus (ADR-0013)
uv run pytest -m corpus -s             # acceptance run on the real PDFs (skipped if absent)
uv sync --extra ml                     # sentence-transformers + CPU torch for real bge-m3
uv run python scripts/ingest_local.py --collection c --ts-config turkish FILE...  # timings
python -m documind.workers.ingestion_worker   # the ingestion worker (compose service "worker")
docker compose up --build              # full stack: api, worker, postgres, redis, ui
uv run alembic upgrade head            # apply DB migrations
uv run alembic upgrade head --sql      # render the migration DDL for review (no DB needed)
uv run mypy evals                      # the eval code is type-checked too (CI)
uv run mypy --platform linux src evals # what CI sees: we develop on Windows, CI runs Linux
uv run python -m evals.tools.validate_dataset   # dataset checks against the frozen PDFs
uv run python -m evals.runner --stage retrieval --configs vector,hybrid,hybrid_rerank \
    --database-url postgresql+asyncpg://documind:documind@localhost:5432/postgres   # nightly tier
uv run python -m evals.runner --stage retrieval --embedding minilm --configs vector,hybrid \
    --database-url ...                 # PR tier (no reranker)
uv run python -m evals.gate check --report evals/reports/<ts>/report.json \
    --baseline evals/baselines/retrieval_baseline.json   # or retrieval_baseline.minilm.json
uv run python -m evals.tools.calibrate_gate --report evals/reports/<nightly>/report.json  # gate threshold (ADR-0005)
uv run python -m evals.preview --provider ollama   # qa_v1 + injection through /v1/query, real LLM (never in CI)
uv run python scripts/ollama_bench.py --models qwen3.5:4b --think off   # local model comparison
DOCUMIND_LIVE=1 uv run pytest -m live              # live LLM tests (Ollama by default; never in CI)
uv run python -m evals.tools.calibrate_cache       # L2 threshold/signature table (bge-m3, cache_pairs_v1)
uv run python -m evals.tools.calibrate_cache --pairs evals/datasets/cache_pairs_holdout_v1.jsonl \
    --out evals/reports/cache-calibration-holdout   # the same on the independent holdout set
uv run python scripts/bench_cache.py --api-url http://localhost:8001 --flush   # miss vs L1 vs L2 + Redis entry sizes
PYTHONPATH=src .venv-cuda/Scripts/python scripts/bench_model_device.py --devices cuda   # CUDA venv: docs/gpu-measurement.md
.venv-cuda/Scripts/python -m evals.runner --stage retrieval --device cuda ...      # eval on the GPU (float16)
docker compose --profile ml up --build -d          # api-ml (8001) with bge-m3 + gte, own DB documind_ml
docker compose --profile ml run --rm worker-ml     # batch ingestion job: drains the queue, then exits
python -m evals.full generate|judge|embed|sample|flip|report   # Phase 6 answer-level eval in stages (ADR-0016)
uv run python scripts/ram_watchdog.py PIDFILE LOG --floor-gb 0.5 --commit-floor-gb 1.0   # around every model run
uv run python scripts/load_test.py --api-url http://127.0.0.1:8001   # 1/2/4 clients, L1 off/on (needs >= 10 GB commit headroom)
UI_API_URL=http://host.docker.internal:8001 docker compose up -d --no-deps ui   # Streamlit UI against a host API
```

The live demo and its go / no-go check: [docs/demo-runbook.md](docs/demo-runbook.md).

### Local environment notes

- The repository lives at `C:\dev\documind` (outside OneDrive: syncing thousands of `.venv` files
  causes locks and slowness). The virtualenv is the default `.venv` inside the project.
- **Fallback:** if Windows reports a "file name too long" or DLL load error, move the venv to a
  short path with `UV_PROJECT_ENVIRONMENT=%USERPROFILE%\.venvs\documind`. Phase 1 did not need
  it: `.venv` in the project works.
- `.gitattributes` forces LF line endings, because the Docker image and CI run on Linux.
- **Memory budget:** Docker Desktop has 7.6 GiB. `api-ml` needs 4g (measured), and so does an
  ML worker. **`worker-ml` is therefore a batch ingestion job, a worker scaled to zero**: it is
  not started by `up`, `run` drains the queue and exits (`WORKER_EXIT_WHEN_IDLE=true`). The
  Docker VM memory is not raised (user decision, 2026-12-20). Ollama runs natively on the
  host, on the GPU (RTX 5060 Laptop, 8 GB VRAM), outside the Docker budget.
- **GPU:** the CUDA torch build lives in a scratch venv `.venv-cuda` (gitignored; torch 2.16.0
  `cu132`, commands in [docs/gpu-measurement.md](docs/gpu-measurement.md)); there is no
  `ml-cuda` extra and no compose `gpu` profile (an image build was not verified within the
  Docker memory budget). On this machine host RAM is the limit: a process with bge-m3 + gte
  peaks at ~4 GB RSS even on CUDA.
- Integration tests and `docker compose` need a running Docker daemon. Without one, the
  integration tests are skipped, not failed.
- The compose project is named **`documind-rag`** (top-level `name:` in docker-compose.yml), so
  containers, networks and volumes are `documind-rag_*` / `documind-rag-*`. On this machine an
  older, unrelated compose project called `documind` exists. Its volumes (`documind_pgdata`,
  `documind_redisdata`) hold a different schema that also records Alembic revision `0001`. In
  Phase 1 our stack accidentally reused them, which led to ADR-0009. The leftover `documind_*`
  volumes (including `documind_postgres_data`, `documind_api_storage` and `documind_storage`
  from our own early runs) are **not touched**. Never delete them without asking the user.

---

## 6. Roadmap

- [x] **Phase 1: Foundation** — uv project, settings/logging/errors, app factory + lifespan, health endpoint, Docker Compose (Postgres+pgvector, Redis), Alembic with the full schema, domain entities + ports, fake providers, CI (ruff, mypy, import-linter, unit tests).
- [x] **Phase 2: Ingestion** — collections/documents API, file storage, parsers, structure-aware chunker, Postgres job queue worker (SKIP LOCKED, lease, backoff), embeddings, atomic chunk swap.
- [x] **Phase 3: Retrieval + eval dataset** — vector, lexical, RRF fusion, cross-encoder rerank, retrieval modes A/B/C, eval corpus + `qa_v1.jsonl`, Hit@k/MRR/nDCG, retrieval baseline and CI gate.
- [x] **Phase 4: Generation + Guardrails** — prompt builder, LLM providers with native structured output, evidence gate, `answerable` flag, citation verifier, input/output guards, query endpoint.
- [x] **Phase 5: Cache + Observability** — L1 exact + L2 semantic cache with generational invalidation, rate limiting, request_id/structured logs, `query_logs` stage timings, token and cost accounting, P95/hit-rate SQL.
- [x] **Phase 6: Eval + UI + Polish** — LLM-judge metrics and abstention accuracy, eval runner reports, nightly workflow, Streamlit UI, README, demo script.
  - Note: the judge settings (`JUDGE_PROVIDER`, `JUDGE_MODEL`) and the settings validation **judge ≠ generator** are added in this phase. They were deliberately left out of Phase 1.
