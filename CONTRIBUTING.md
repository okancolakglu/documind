# Contributing to DocuMind

DocuMind is a **Hybrid RAG + Guardrails + Automated Evaluation** platform. Every architectural
decision is recorded in an ADR and must be defensible. This page holds the rules for changing
the code, the definition of done and the commands. The design itself is in
[docs/architecture.md](docs/architecture.md) and the ADRs in [docs/adr/](docs/adr/).

## Rules

1. **Architecture first.** Code must not contradict [docs/architecture.md](docs/architecture.md)
   or the ADRs. To change a decision, **write a new ADR first** (copy
   [docs/adr/0000-template.md](docs/adr/0000-template.md)), mark the old one
   `Superseded by ADR-XXXX`, then change the code.
2. **No paid LLM APIs in tests or CI.** Tests use the `fake` providers (LLM, embeddings,
   reranker, judge). Live tests against a real model are opt-in (`DOCUMIND_LIVE=1`) and never
   run in CI.
3. **No business logic in routers.** A router parses input, calls one service or orchestrator
   method and maps the result to a response schema. Functions are small, fully typed and as
   pure as possible; I/O lives at the edges (repositories, providers).
4. **Concrete adapters are chosen only in `providers/factory.py`**, from settings. Everything
   else depends on the Protocols in `domain/ports.py`.
5. **English** for code, comments, docstrings, commit messages and documentation.
6. **Migrations.** A pushed migration is never changed; write a new one. If an unpushed
   migration changes locally, rebuild every database that applied it (drop +
   `alembic upgrade head`). No hand-written DDL against a database. Check whether a rebuild
   would lose data before doing it.
7. **Measurements.** Results in the docs come from measurements, and these rules keep them
   honest and keep a small machine alive (they were learned on a 16 GB laptop):
   - Do not start a measurement with less than 3 GB available RAM. Record RAM, VRAM and the
     Windows commit charge (used / limit) before and after every step.
   - Run `scripts/ram_watchdog.py` (floor 0.5 GB available, 1 GB commit headroom) around every
     run that loads models, with only the processes started for that run in its PID file. Commit
     can run out while RAM is still available (measured: 24.24 / 24.21 GB with 1.04 GB free),
     and Ollama's `llama-server` grows by ~225 MiB of host RAM per RAG query
     ([docs/demo-runbook.md](docs/demo-runbook.md)).
   - Thresholds and floors are not relaxed to make a run pass, and a run that trips a guard is
     not silently retried.
   - Large models run one after another, never side by side (`OLLAMA_NUM_PARALLEL=1`, one model
     loaded).
   - Results that the docs cite are frozen under [docs/results/](docs/results/);
     `evals/reports/` is gitignored scratch.
8. **A holdout set is used once.** `qa_holdout_v1` has been run and read, so it no longer gives
   an unbiased estimate for a decision taken after that. A retrieval or threshold change made
   because of its results needs a new holdout (`qa_holdout_v2`) written before the change is
   measured. Never tune on a test set (reranker, threshold, classifier, regex rules); report
   the result instead.

## Definition of done

- `uv run ruff check .` and `uv run ruff format --check .` pass.
- `uv run mypy src`, `uv run mypy evals` and `uv run mypy --platform linux src evals` pass
  (strict). CI runs on Linux and also checks `--platform win32`. Split platform-specific code
  with `if sys.platform == "win32": ... else: ...`, so mypy checks each branch on its platform;
  no `type: ignore` for it.
- `uv run lint-imports` passes.
- `uv run pytest -m "not integration"` and `uv run pytest -m integration` are green.
- New behaviour has tests, and no test calls a paid API.
- Docs and ADRs are updated if anything architectural changed.

## Tech stack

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
| UI | Web frontend (Starlette proxy, plain ES modules; ADR-0017) |
| Runtime | Docker Compose |
| Tests | pytest, pytest-asyncio, testcontainers |
| Quality | ruff, mypy (strict), import-linter |
| CI | GitHub Actions |

Defaults:

- Embedding model `BAAI/bge-m3` (dim 1024). Reranker
  `Alibaba-NLP/gte-multilingual-reranker-base`, 20 candidates, `max_length` 512
  ([ADR-0012](docs/adr/0012-reranker-model-and-budget.md)). Every Hugging Face model is pinned
  to a full commit SHA.
- Postgres text-search configuration per collection: `simple`, `turkish` or `english`.
- Local LLM `qwen3.5:4b` through Ollama with thinking off
  ([ADR-0007](docs/adr/0007-provider-agnostic-ports.md)); OpenAI, Anthropic and Gemini adapters
  exist behind the same port.
- The judge model always differs from the generator
  ([ADR-0016](docs/adr/0016-local-llm-judge.md)).
- Evidence threshold 0.40, calibrated for the pinned reranker (`EVIDENCE_THRESHOLD_CALIBRATED_FOR`).
  Changing the reranker model or revision means re-calibrating
  (`evals.tools.calibrate_gate`); the API warns at startup on a mismatch.
- Not used, by decision ([ADR-0007](docs/adr/0007-provider-agnostic-ports.md)): LiteLLM,
  LangChain.

## Repository layout (Clean Architecture)

```
src/documind/
  main.py           app factory + lifespan
  core/             settings, logging, errors
  domain/           entities and Protocol ports, pure Python
  api/              dependencies, middleware, security, routers/
  schemas/          Pydantic DTOs
  models/           SQLAlchemy ORM models
  db/               engine and sessions
  repositories/     all SQL lives here
  services/         ingestion/, retrieval/, generation/, guardrails/, cache/, security/,
                    rag_orchestrator.py
  providers/        llm/, embeddings/, reranker/, classifiers/, storage/, tokenizers/,
                    factory.py (the only place a concrete adapter is chosen)
  workers/          ingestion worker
  observability/    stopwatch, cost, background log writer
  web/              web frontend: static page and an allowlisting proxy to the API
evals/              datasets/ (corpus, qa_v1, holdout, injection, cache pairs), metrics/,
                    judges/, baselines/, runner.py, gate.py, full.py, tools/
migrations/         Alembic
tests/              unit/, integration/ (testcontainers), live/ (opt-in)
scripts/            corpus download, benchmarks, load test, RAM watchdog (scripts/README.md)
docker/             Dockerfiles
docs/               architecture.md, adr/, results/, images/, runbooks
```

### Dependency rules (import-linter, enforced in CI)

- `documind.domain` imports nothing from fastapi, sqlalchemy, redis or asyncpg, and no other
  documind layer.
- `documind.services` does not import fastapi, `documind.api` or `documind.workers`.
- `documind.repositories` does not import `documind.services`, `documind.api`,
  `documind.providers` or `documind.workers`.
- `documind.providers` does not import `documind.api`, `documind.services`,
  `documind.repositories` or `documind.workers`.
- Concrete adapters are imported only by `documind.providers.factory`.
- The web frontend (`web`) talks to the API over HTTP only, and no layer depends on it.

The contracts are in `pyproject.toml` (`[tool.importlinter]`).

## Commands

```bash
uv sync                                # install deps (incl. dev group)
uv sync --extra ml                     # sentence-transformers + CPU torch for the real models
uv run ruff check . && uv run ruff format --check .
uv run mypy src && uv run mypy evals
uv run mypy --platform linux src evals # what CI sees when developing on Windows
uv run lint-imports                    # architecture contracts
uv run pytest -m "not integration"     # unit tests (no Docker)
uv run pytest -m integration           # integration tests (testcontainers: Postgres, Redis)
uv run pytest -m corpus -s             # acceptance run on the real PDFs (skipped if absent)
DOCUMIND_LIVE=1 uv run pytest -m live  # live LLM tests (Ollama by default; never in CI)

docker compose up --build              # fake stack: api, worker, postgres, redis, web
docker compose --profile ml up --build -d          # api-ml (:8001) with bge-m3 + gte, DB documind_ml
docker compose --profile ml run --rm worker-ml     # batch ingestion job: drains the queue, exits
UI_API_URL=http://host.docker.internal:8001 docker compose up -d --no-deps web  # UI against a host API
uv run python -m documind.web.export site   # static demo site, as .github/workflows/pages.yml publishes it
uv run alembic upgrade head            # apply migrations
uv run alembic upgrade head --sql      # render the migration DDL for review (no DB needed)
python -m documind.workers.ingestion_worker   # the ingestion worker (compose service "worker")

uv run python scripts/download_corpus.py      # verify / refresh the frozen eval corpus (ADR-0013)
uv run python -m evals.tools.validate_dataset # dataset checks against the frozen PDFs
uv run python -m evals.runner --stage retrieval --configs vector,hybrid,hybrid_rerank \
    --database-url postgresql+asyncpg://documind:documind@localhost:5432/postgres   # nightly tier
uv run python -m evals.runner --stage retrieval --embedding minilm --configs vector,hybrid \
    --database-url ...                 # PR tier (no reranker)
uv run python -m evals.gate check --report evals/reports/<ts>/report.json \
    --baseline evals/baselines/retrieval_baseline.json   # or retrieval_baseline.minilm.json
uv run python -m evals.tools.calibrate_gate --report evals/reports/<nightly>/report.json
uv run python -m evals.tools.calibrate_cache  # L2 threshold / signature table (add --pairs for the holdout)
uv run python -m evals.preview --provider ollama   # qa_v1 + injection through /v1/query (never in CI)
python -m evals.full generate|judge|embed|sample|flip|report   # answer-level eval in stages (ADR-0016)
```

Measurement and benchmark scripts are listed in [scripts/README.md](scripts/README.md). The
live demo and its go / no-go check: [docs/demo-runbook.md](docs/demo-runbook.md). GPU setup
and measurements: [docs/gpu-measurement.md](docs/gpu-measurement.md).

## Environment notes

- `.gitattributes` forces LF line endings, because the Docker image and CI run on Linux.
- On Windows, if a "file name too long" or DLL load error appears, move the virtualenv to a
  short path with `UV_PROJECT_ENVIRONMENT=%USERPROFILE%\.venvs\documind`. Keep the repository
  outside synced folders (OneDrive and the like): syncing thousands of `.venv` files causes
  locks.
- Memory: `api-ml` needs `mem_limit` 4g (measured), and so does an ML worker. With a small
  Docker memory budget, `worker-ml` is a batch job (a worker scaled to zero): `up` does not start
  it, `run` drains the queue and exits (`WORKER_EXIT_WHEN_IDLE=true`). Ollama runs natively on
  the host, outside the Docker budget.
- GPU: there is no `ml-cuda` extra and no compose GPU profile. A CUDA torch build in a separate
  virtualenv is described in [docs/gpu-measurement.md](docs/gpu-measurement.md).
- Integration tests and `docker compose` need a running Docker daemon. Without one, the
  integration tests are skipped, not failed.
- The compose project is named `documind-rag` (top-level `name:`), so containers, networks and
  volumes do not collide with another project called `documind`. `/ready` checks the Alembic
  revision for the same reason ([ADR-0009](docs/adr/0009-readiness-checks-schema-version.md)).
