# DocuMind

Production-grade **Hybrid RAG + Guardrails + Automated Evaluation** for enterprise documents.
Every architectural decision is recorded: see [docs/architecture.md](docs/architecture.md) and
the ADRs in [docs/adr/](docs/adr/).

> Status: **Phase 1 (Foundation)**. App skeleton, configuration, schema, fake providers, health
> and readiness probes, Docker and CI. Ingestion, retrieval and generation arrive in later phases
> (see the roadmap in [CLAUDE.md](CLAUDE.md)).

## Quick start (Docker)

Requirements: Docker Desktop / Docker Engine with Compose v2.

```bash
cp .env.example .env          # optional, defaults work as-is
docker compose up --build     # postgres, redis, one-shot migrate, api
```

Then:

```bash
curl http://localhost:8000/health   # liveness  -> {"status":"ok"}
curl http://localhost:8000/ready    # readiness -> Postgres, pgvector, Redis checks (503 if any fails)
```

Optional local LLM: `docker compose --profile ollama up`.

## Local development

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                # install deps incl. dev group
docker compose up -d postgres redis    # infrastructure only
uv run alembic upgrade head            # apply migrations
uv run uvicorn documind.main:create_app --factory --reload
```

Quality gates (the same ones CI runs):

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run lint-imports                    # architecture contracts
uv run pytest -m "not integration"     # unit tests, no Docker needed
uv run pytest -m integration           # testcontainers: real Postgres + pgvector, Redis
```

Review the migration DDL without a database: `uv run alembic upgrade head --sql`.

## Layout

```
src/documind/   main.py, core/, domain/, api/, schemas/, models/, db/, repositories/,
                services/, providers/, workers/, observability/
migrations/     hand-written Alembic migrations
tests/          unit/ (no infrastructure) and integration/ (testcontainers)
docker/         Dockerfile
docs/           architecture.md and ADRs
```
