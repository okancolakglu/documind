# DocuMind

Production-grade **Hybrid RAG + Guardrails + Automated Evaluation** for enterprise documents.
Every architectural decision is recorded: see [docs/architecture.md](docs/architecture.md) and
the ADRs in [docs/adr/](docs/adr/).

> Status: **Phase 5 (Cache + observability) complete.**
>
> - Ingestion: Postgres job queue, structure-aware chunking, atomic chunk swap.
> - Hybrid retrieval: pgvector HNSW + Postgres full-text search, RRF, cross-encoder rerank.
> - `POST /v1/query`: grounded answers with verified citations. The defence has three layers:
>   an evidence gate, the model's `answerable` flag, and citation verification. There are
>   also input and output guards
>   ([ADR-0005](docs/adr/0005-hallucination-defense-and-guardrails.md)).
> - LLM adapters for Ollama, OpenAI, Anthropic and Gemini, with vendor-native structured
>   output ([ADR-0007](docs/adr/0007-provider-agnostic-ports.md)).
> - Reproducible retrieval evaluation with a two-tier CI gate.
> - Two-level answer cache with generational invalidation: L1 exact, L2 semantic in **shadow
>   mode** until measured safe ([ADR-0006](docs/adr/0006-generational-semantic-cache.md)).
> - API keys, a Redis rate limit with an in-process fallback
>   ([ADR-0015](docs/adr/0015-api-keys-and-rate-limiting.md)), `query_logs` with stage timings,
>   tokens and cost, and `GET /v1/metrics` (P50/P95/P99, hit rates, refusals, cost; ADR-0008).
>
> Phase 6 (LLM-judge evaluation, UI) is next (see the roadmap in [CLAUDE.md](CLAUDE.md)).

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

The default stack uses fake embeddings, a fake reranker and a fake LLM. `/v1/query` works end
to end and refuses every question. Use it to check the wiring, not answer quality.

### Real models (profile `ml`)

```bash
docker compose --profile ml up --build -d   # migrate-ml + api-ml on :8001 (bge-m3 + gte)
# upload documents to http://localhost:8001/v1/collections/{id}/documents, then:
docker compose --profile ml run --rm worker-ml   # batch ingestion job: drains the queue, exits
```

- **`api-ml`** answers queries. It holds bge-m3 for query embeddings and the gte reranker.
  Measured memory: `mem_limit 4g`; at 3g it is OOM-killed under 5 parallel queries.
- **`worker-ml` is a batch ingestion job, a worker scaled to zero.** `up` does not start it.
  `run` starts it, it processes every claimable job, and it exits (`WORKER_EXIT_WHEN_IDLE`).
  It needs up to 4g while it runs. With 7.6 GiB of Docker memory, api-ml and a resident
  worker-ml do not fit together, so the worker only exists while there is something to ingest.
  A job waiting for its retry backoff stays queued for the next run.
- **The LLM is Ollama, running natively on the host** (`ML_OLLAMA_BASE_URL`, default
  `host.docker.internal:11434`). It is outside the Docker memory budget. The default model is
  `qwen3.5:4b` with thinking off ([ADR-0007](docs/adr/0007-provider-agnostic-ports.md),
  "Local model choice").
- The `ml` services use their own database, `documind_ml`. Chunks embedded with different
  models never share one index.

Optional Ollama in Docker instead: `docker compose --profile ollama up`.

### Cache, keys, metrics

- **Keys.** `API_KEYS` (comma-separated) protects every `/v1` route with `X-API-Key`;
  `ADMIN_API_KEYS` protects `/v1/metrics`. Empty keys switch authentication off with a startup
  warning; that is allowed only with `ENVIRONMENT=dev` or `test`. `staging` and `prod` refuse to
  start without both. `/health` and `/ready` are always open.
- **Rate limit.** `RATE_LIMIT_REQUESTS` per `RATE_LIMIT_WINDOW_SECONDS` per key (or IP), 429 with
  `Retry-After`. While Redis is down every API process limits on its own
  (`X-RateLimit-Mode: degraded`).
- **Cache.** L1 exact hits answer in a few milliseconds without the models or the LLM. L2
  (semantic) runs in `CACHE_SEMANTIC_MODE=shadow`: it looks up and logs what it would have
  served, but never serves it. Measured: Turkish negation suffixes make "işlenebilir mi" and
  "işlenemez mi" near-identical to the embedding model. On the independent holdout set the only
  setting without false hits (threshold 0.98 plus the negation and direction signatures)
  serves 1 of 16 paraphrases, and word signatures cannot catch role swaps ("işverenin" /
  "işçinin fesih hakkı"). Turning L2 on needs a cross-encoder check of the question pair
  (future work; [ADR-0006](docs/adr/0006-generational-semantic-cache.md)). `REDIS_URL` must use
  database 0.
- **Privacy.** `QUERY_LOG_MODE=full` stores questions in `query_logs` (development). **Use
  `QUERY_LOG_MODE=hash` with a secret `QUERY_LOG_HASH_KEY` in production**: only a keyed hash
  of each question is stored. `off` stores neither.
- **Metrics.** `GET /v1/metrics?window=1h&collection_id=...` with an admin key.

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
uv run mypy src evals
uv run lint-imports                    # architecture contracts
uv run pytest -m "not integration"     # unit tests, no Docker needed
uv run pytest -m integration           # testcontainers: real Postgres + pgvector, Redis
```

Review the migration DDL without a database: `uv run alembic upgrade head --sql`.

## Retrieval evaluation

Corpus: four public PDFs (İş Kanunu 4857, KVKK 6698, NIST CSF 2.0, NIST AI RMF 1.0).

Dataset: 25 hand-labelled questions in [evals/datasets/qa_v1.jsonl](evals/datasets/qa_v1.jsonl).
20 are answerable and 5 are unanswerable. Each label is gold evidence text checked against the
PDFs ([ADR-0013](docs/adr/0013-evaluation-dataset-and-relevance.md)).

Models: bge-m3 embeddings and `gte-multilingual-reranker-base`, with 20 candidates and
`max_length` 512 ([ADR-0012](docs/adr/0012-reranker-model-and-budget.md)).

Hardware: CPU only. The table below is the committed nightly baseline,
[evals/baselines/retrieval_baseline.json](evals/baselines/retrieval_baseline.json):

| config | Hit@1 | Hit@5 | MRR@10 | coverage nDCG@5 | Recall@5 | p50 / p95 latency |
|---|---|---|---|---|---|---|
| A `vector` | 0.700 | 0.900 | 0.815 | 0.795 | 0.850 | 50 / 54 ms |
| B `hybrid` (RRF, no rerank) | 0.550 | 0.850 | 0.705 | 0.730 | 0.825 | 51 / 56 ms |
| C `hybrid_rerank` (default) | **0.800** | **1.000** | **0.879** | **0.893** | **0.975** | 2.8 / 4.7 s |

> **Read with care: the dataset is small.** There are 20 answerable questions, so one question
> moves Hit@k by 0.05. **Most differences in this table are one or two questions.** The
> reranker and its settings were chosen on these same questions, so C's numbers are
> optimistic (selection bias). Phase 6 re-validates them with bootstrap confidence intervals
> and new questions.
>
> The latency is a CPU demo figure. Production needs a GPU or a smaller reranker.

What the numbers do show:

- **Rerank pays for itself.** The fused top-20 already holds every gold passage (candidate
  recall 1.0), and the cross-encoder orders them.
- **Unreranked RRF hybrid is worse than vector alone** with a strong embedding. It is a
  measurement point, not a production mode ([ADR-0004](docs/adr/0004-hybrid-retrieval-rrf-rerank.md)).

Reproduce:

```bash
uv sync --extra ml
docker compose up -d postgres
uv run python -m evals.runner --stage retrieval --configs vector,hybrid,hybrid_rerank \
    --database-url postgresql+asyncpg://documind:documind@localhost:5432/postgres
uv run python -m evals.gate check --report evals/reports/<ts>/report.json \
    --baseline evals/baselines/retrieval_baseline.json
```

The runner creates a throwaway database (`documind_eval_<ts>`) and drops it afterwards. It
ingests the corpus through the production pipeline and writes `report.json` and `summary.md`
to `evals/reports/<ts>/`.

Answer-level preview with a real LLM (local Ollama; never in CI):
`uv run python -m evals.preview --provider ollama`. See
[ADR-0005](docs/adr/0005-hallucination-defense-and-guardrails.md) "Answer preview" for the
last run.

CI runs two tiers ([ADR-0008](docs/adr/0008-observability-and-evaluation.md)):

- **Every PR:** a small-model gate (MiniLM, configs A/B), about 1.5 min, against
  `retrieval_baseline.minilm.json`.
- **Nightly and on demand:** the full A/B/C with the production models.

## Layout

```
src/documind/   main.py, core/, domain/, api/, schemas/, models/, db/, repositories/,
                services/, providers/, workers/, observability/
migrations/     hand-written Alembic migrations
tests/          unit/ (no infrastructure) and integration/ (testcontainers)
evals/          corpus + dataset, metrics, runner, gate, baselines (reports/ is gitignored)
docker/         Dockerfile
docs/           architecture.md and ADRs
```
