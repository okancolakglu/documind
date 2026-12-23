# DocuMind — Architecture

This document describes the target architecture of DocuMind. It is binding: code that contradicts
it (or the ADRs in [adr/](adr/)) is not merged. Changes go through a new ADR first.

## 1. Goals and non-goals

**Goals**

- Answer questions over an enterprise document corpus with **verifiable citations**
  (document, page, quote).
- **Refuse rather than hallucinate** when the corpus does not contain the answer.
- Hybrid retrieval (dense + lexical) with reranking, measured by a **reproducible eval** that
  gates every PR.
- Operate like a production service: durable ingestion, idempotent uploads, caching with correct
  invalidation, per-stage latency and cost observability.
- Stay **provider-agnostic** (OpenAI, Anthropic, Gemini, Ollama, fake).

**Non-goals (for now)**

- Multi-tenant authorization beyond API keys and collections.
- Agentic multi-step tool use.
- OCR of scanned documents.

## 2. Layering

Clean Architecture with dependency rules enforced by import-linter (see [CONTRIBUTING.md](../CONTRIBUTING.md)):

| Layer | Package | May depend on |
|---|---|---|
| Domain | `documind.domain` | stdlib only |
| Services | `documind.services` | domain, schemas, core, repositories via ports/DI, observability |
| Repositories | `documind.repositories` | domain, models, db, core |
| Providers | `documind.providers` | domain, core |
| API | `documind.api` | services, schemas, core, providers.factory via deps |
| Workers | `documind.workers` | services, repositories, providers.factory, core |

Concrete adapters are chosen **only** in `providers/factory.py`.

## 3. Component diagram

```mermaid
flowchart LR
    subgraph Clients
        UI["Streamlit UI"]
        WEB["Web frontend + proxy<br/>(ADR-0017)"]
        EXT["API clients"]
        EVAL["Eval runner"]
    end

    subgraph API["FastAPI app"]
        MW["Middleware - request_id, rate limit, logging"]
        RT["Routers - no business logic"]
    end

    subgraph Services
        ORCH["RAG orchestrator"]
        ING["Ingestion pipeline"]
        RET["Hybrid retrieval"]
        GEN["Answer service"]
        GRD["Guardrails"]
        CACHE["Exact and semantic cache"]
    end

    subgraph Ports["Domain ports"]
        PLLM["LLMProvider"]
        PEMB["EmbeddingProvider"]
        PRR["Reranker"]
        PFS["FileStorage"]
    end

    subgraph Adapters["providers - chosen in factory"]
        AL["OpenAI - Anthropic - Gemini - Ollama - Fake"]
        AE["sentence-transformers bge-m3"]
        AR["cross-encoder gte-multilingual-reranker-base"]
        AS["Local or object storage"]
    end

    WK["Ingestion worker"]
    REPO["Repositories - all SQL"]
    PG[("PostgreSQL 17 + pgvector")]
    RD[("Redis 8 + RediSearch")]

    UI --> MW
    WEB --> MW
    EXT --> MW
    EVAL --> RET
    MW --> RT
    RT --> ORCH
    RT --> ING
    ORCH --> GRD
    ORCH --> CACHE
    ORCH --> RET
    ORCH --> GEN
    RET --> REPO
    ING --> REPO
    WK --> ING
    REPO --> PG
    CACHE --> RD
    MW --> RD
    GEN --> PLLM
    RET --> PEMB
    RET --> PRR
    ING --> PEMB
    ING --> PFS
    PLLM -.-> AL
    PEMB -.-> AE
    PRR -.-> AR
    PFS -.-> AS
```

## 4. Ingestion

See [ADR-0001](adr/0001-postgres-ingestion-queue.md), [ADR-0002](adr/0002-atomic-chunk-swap.md),
[ADR-0003](adr/0003-structure-aware-chunking.md), [ADR-0010](adr/0010-upload-validation-and-streaming.md),
[ADR-0011](adr/0011-turkish-case-folding.md).

**Endpoints (Phase 2)**

| Method and path | Result |
|---|---|
| `POST /v1/collections` `{name, ts_config}` | 201 collection; 409 if the name exists |
| `GET /v1/collections?limit&cursor` | keyset page `{items, next_cursor}` |
| `POST /v1/collections/{id}/documents` (multipart `file`) | 202 `{document_id, status, new_version}` for a new document or version; 200 for identical content; 413 / 415 / 404 |
| `GET /v1/collections/{id}/documents?limit&cursor` | keyset page on `(created_at, id)` with an opaque cursor |
| `GET /v1/documents/{id}` | the document with `latest_job` |
| `DELETE /v1/documents/{id}` | 204; chunks and jobs cascade, `corpus_version` + 1 |

- The upload body is **streamed**: size-limited while reading (`MAX_UPLOAD_MB`, behind the
  reverse-proxy limit), written to a temporary file, and hashed while streaming. Its type is
  checked by magic bytes, extension and MIME together (ADR-0010).
- `UNIQUE(collection_id, content_sha256)` makes uploads idempotent: identical bytes return the
  existing document, even under another file name. `UNIQUE(collection_id, filename)` turns the
  same name with new content into a **new version** of the same document. File names are
  normalised to NFC.
- The file is moved into `FileStorage` under a content-addressed key **before** the
  transaction. The `documents` row and the `ingestion_jobs` row are then written in **one
  transaction** (outbox pattern: no dual write between the DB and a queue).
- A separate worker process claims jobs with `SELECT … FOR UPDATE SKIP LOCKED`. `locked_at` is a
  **lease** renewed by a heartbeat. A separate reclaim step returns expired `RUNNING` jobs to
  `QUEUED`, or marks them `FAILED` once attempts are exhausted (poison pill). Every worker write
  is **fenced** on `locked_by`.
- Retries use exponential backoff with jitter via `run_after`. After `max_attempts` the job is
  `FAILED`, and a document on first ingestion is `FAILED` with `error_message`. Permanent errors
  (corrupt, encrypted or scanned PDF) fail at once.
- Embeddings are computed **outside** any transaction. Then one short transaction locks the
  document, fences the job, checks the content hash is still current, deletes the old chunks,
  inserts the new ones (with app-folded `search_text`), marks the document `READY` and increments
  `collections.corpus_version`.
- Document status: `PENDING → PROCESSING → READY | FAILED`.
  Job status: `QUEUED → RUNNING → SUCCEEDED | FAILED` (a retryable failure returns the job to
  `QUEUED` with a later `run_after`).
- **Re-indexing** a READY document keeps it `READY`, and its old chunks are served until the
  atomic swap (ADR-0002). Progress is visible through `latest_job` in the document resource:

  `GET /v1/documents/{id}`

  ```json
  {
    "id": "6f1c…",
    "collection_id": "a2b9…",
    "filename": "hr-policy-2024.pdf",
    "status": "READY",
    "version": 2,
    "page_count": 18,
    "chunk_count": 64,
    "error_message": null,
    "created_at": "…",
    "processed_at": "…",
    "latest_job": {
      "id": 42,
      "status": "RUNNING",
      "attempts": 1,
      "max_attempts": 5,
      "run_after": "…",
      "last_error": null,
      "created_at": "…"
    }
  }
  ```

  `latest_job` is the job with the highest `id` for the document. It is `null` only if no job
  exists. The UI shows "re-processing" when `status = READY` and `latest_job.status` is `QUEUED`
  or `RUNNING`.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as API
    participant S as FileStorage
    participant P as Postgres
    participant W as Worker
    participant E as Embedding provider

    C->>A: POST document upload
    A->>A: compute content sha256
    A->>S: put file under content-addressed key
    A->>P: BEGIN - insert document PENDING - insert job QUEUED - COMMIT
    A-->>C: 202 Accepted with document id

    loop poll every few seconds
        W->>P: reclaim RUNNING jobs with expired lease - QUEUED or FAILED when attempts are exhausted
        W->>P: claim one QUEUED due job FOR UPDATE SKIP LOCKED - attempts plus 1
        P-->>W: job row
        W->>P: set job RUNNING with locked_by and locked_at - set PENDING document PROCESSING
    end

    W->>S: read file
    W->>W: parse and structure-aware chunk
    W->>E: embed chunk texts with contextual headers - no open transaction
    E-->>W: vectors
    Note over W,P: heartbeat renews locked_at while the worker runs

    alt success
        W->>P: BEGIN - lock document - job SUCCEEDED only if locked_by is me - check sha unchanged - delete old chunks - insert new chunks - document READY - corpus_version plus 1 - COMMIT
    else lease lost - fenced update matched no row
        W->>P: ROLLBACK - nothing written
    else retryable error and attempts below max
        W->>P: job QUEUED - run_after now plus backoff with jitter - last_error
    else attempts exhausted
        W->>P: job FAILED - document FAILED with error_message
    end
```

## 5. Query path

See [ADR-0004](adr/0004-hybrid-retrieval-rrf-rerank.md),
[ADR-0005](adr/0005-hallucination-defense-and-guardrails.md),
[ADR-0006](adr/0006-generational-semantic-cache.md),
[ADR-0008](adr/0008-observability-and-evaluation.md).

1. **Input guard**: length limit, rule-based prompt-injection detection. An optional classifier
   exists but is off by default: it blocks too many legitimate Turkish questions (ADR-0005).
2. **L1 exact cache**: key on the normalized query hash plus collection, `corpus_version`,
   answer fingerprint (models + prompt version), retrieval mode and question language.
   `corpus_version` is read from Postgres (source of truth).
3. **Embed the query once**; the same vector is reused for L2 and vector search.
4. **L2 semantic cache** (`CACHE_SEMANTIC_MODE`, default `shadow`): Redis KNN filtered by the
   same scope tags, cosine >= `CACHE_SIMILARITY_THRESHOLD` (0.95), and the question's signature
   (numbers, dates; negation and direction behind flags) must match exactly. In `shadow` mode the
   would-be hit is only logged; the answer is computed as on a miss (ADR-0006, Calibration).
5. **Parallel hybrid search**: vector top-50 (HNSW cosine) and lexical top-50
   (`websearch_to_tsquery` + `ts_rank_cd`), each on **its own AsyncSession**.
6. **RRF fusion** in Python, `k = 60`, keep top-20 (ADR-0012). Ties are broken by stable keys
   (document content hash, chunk index, list order), never by chunk id (ADR-0004).
7. **Cross-encoder rerank** in a worker thread, guarded by a semaphore, keep top-5.
8. **Evidence gate**: if the max rerank score is below `EVIDENCE_THRESHOLD`, return
   "Bu bilgi yüklenen belgelerde bulunmuyor." **without calling the LLM**. The score is the
   sigmoid of the rerank logit, so it lies in [0, 1]. The default is **0.40**, calibrated in
   Phase 4 on qa_v1 for one reranker model and revision (ADR-0005 "Calibration result"). The
   API logs a warning at startup if the configured reranker differs from that identity. In the
   `vector` and `hybrid` modes there is no rerank score, so the gate only checks that at least
   one candidate exists. Those modes rely on layers 2 and 3 alone. This also acts as the
   retrieval-score-based scope check. Verdicts: `NO_EVIDENCE` (gate),
   `BLOCKED_INPUT`, `NOT_ANSWERABLE`, `CITATION_FAILED`, `NUMERIC_MISMATCH`, `SCHEMA_INVALID`,
   `OUTPUT_LEAK`, `PASSED` (ADR-0005, Phase 4 amendments).
9. **LLM** with vendor-native structured output; sources are shown only as `[S1]..[S5]` inside
   data delimiters; the model returns `answerable`, `answer`, and `citations[{source_id, quote}]`.
10. **Output guard**: system-prompt leak check (canary), `answerable` check, citation
    verification (`match_key` normalisation, rapidfuzz `partial_ratio >= 90` against the cited
    chunk, quotes stay verbatim in the source language). Invalid citations are dropped; if none
    remain, the answer is refused. **Numeric consistency**: every number of the answer must occur
    in a cited chunk, as digits or words ("270" = "ikiyüzyetmiş"). Otherwise the model gets one
    repair turn, then the answer is refused with `NUMERIC_MISMATCH` (ADR-0005, item 10).
11. **Citation enrichment** on the server: document name and pages come from the DB, never from
    the LLM.
12. **Cache write** (L1 + L2) only for answers that passed guardrails with verified citations.
13. **query_logs** row with stage timings, tokens, cost, cache status, the L2 lookup and the
    guardrail verdict (written for every request, including cache hits and refusals), handed to
    a bounded background writer after the answer is built (ADR-0008, Phase 5 amendments).

Before step 1, every `/v1` route checks `X-API-Key` (constant-time comparison) and a
fixed-window rate limit in Redis, with an in-process fallback when Redis is down (ADR-0015).

```mermaid
flowchart TD
    Q["Query request"] --> IG{"Input guard passes"}
    IG -->|no| REJ["Reject - guardrail verdict BLOCKED_INPUT"]
    IG -->|yes| CV0["Read corpus_version from Postgres"]
    CV0 --> L1{"L1 exact hit"}
    L1 -->|hit| R1["Return cached answer - EXACT_HIT"]
    L1 -->|miss| EMB["Embed query once"]
    EMB --> L2{"L2 semantic hit - cosine at least 0.95 and same numbers and dates"}
    L2 -->|hit| R2["Return cached answer - SEMANTIC_HIT"]
    L2 -->|miss| PAR["Parallel hybrid search"]
    PAR --> VEC["Vector top 50 - HNSW cosine - session A"]
    PAR --> LEX["Lexical top 50 - tsvector - session B"]
    VEC --> RRF["RRF fusion k 60 - keep top 20"]
    LEX --> RRF
    RRF --> RR["Cross-encoder rerank in thread - keep top 5"]
    RR --> EG{"Max rerank score at least EVIDENCE_THRESHOLD"}
    EG -->|no| ABS["Abstain without LLM call"]
    EG -->|yes| LLM["LLM structured output - sources labelled S1 to S5"]
    LLM --> OG{"Output guard - schema valid and answerable"}
    OG -->|no| ABS
    OG -->|yes| CIT{"At least one citation verified - partial ratio 90 or more"}
    CIT -->|no| ABS
    CIT -->|yes| ENR["Enrich citations with document name and pages from DB"]
    ENR --> CW["Write L1 and L2 cache"]
    CW --> RESP["Return answer with citations"]
    REJ --> LOG["Write query_logs row"]
    R1 --> LOG
    R2 --> LOG
    ABS --> LOG
    RESP --> LOG
```

## 6. Evaluation

See [ADR-0008](adr/0008-observability-and-evaluation.md),
[ADR-0013](adr/0013-evaluation-dataset-and-relevance.md) and
[ADR-0016](adr/0016-local-llm-judge.md).

- Dataset: `evals/datasets/qa_v1.jsonl`, 25 questions (20 answerable, 5 unanswerable), each
  labelled with gold evidence text, document and physical page (ADR-0013). Corpus (4 public
  PDFs, committed with SHA-256) in `evals/datasets/corpus/`. Holdout:
  `evals/datasets/qa_holdout_v1.jsonl`, 15 questions (12 answerable) written after the reranker
  and threshold were chosen. It was run and read in Phase 6, so it is now a used test set: a
  change made because of it needs a new holdout.
- Ablation configurations: **A** = `vector`, **B** = `hybrid`, **C** = `hybrid_rerank`.
- Retrieval metrics: Hit@1/3/5, MRR@10, nDCG@5 (standard and coverage), Recall@5, candidate
  recall of the fused list, per category and tag, and per-stage p50/p95 latency.
- **Two-tier deterministic gate** (ADR-0008 amendments):
  - **PR tier:** on every PR, `paraphrase-multilingual-MiniLM-L12-v2`, configs A and B, against
    `evals/baselines/retrieval_baseline.minilm.json`. About 1.5 minutes.
  - **Nightly tier:** cron and manual dispatch, bge-m3 + gte reranker, A/B/C, against
    `evals/baselines/retrieval_baseline.json`.

  The gate fails if **Hit@5 drops by >= 0.04** or **MRR@10 drops by > 0.025**. With
  20 answerable questions that is one lost question, or more than one 1 → 2 rank slip. It
  also fails if the setup fingerprint (dataset hash, model revisions, retrieval and chunking
  settings) differs from the baseline's. Runs are reproducible: identical per-question
  results across fresh ingestions and across Windows and Linux.
- Commands: `python -m evals.runner --stage retrieval ...` writes the report.
  `python -m evals.gate check|write ...` compares a report with a baseline, or writes a new
  baseline.
- Answer level (`python -m evals.full`, manual only, local models, ADR-0016): stages
  generate → judge → embed → sample → flip → report, one large model on the GPU at a time.
  Rule-based abstention accuracy, guardrail verdicts and citation statistics are deterministic
  given the answers. The LLM-judge metrics (Faithfulness, Context Recall, Answer Relevancy) use
  a local judge (`gemma3:12b`) that must differ from the generator, and run on configuration C
  only. Their reliability is checked against blind human labels with a kappa rule fixed before
  labelling; the Phase 6 judge scored kappa 0.00 (0 of 6 human "against" items caught), so the
  judge metrics are an appendix and upper bounds.
- Outputs: `report.json` + `summary.md` in `evals/reports/` (gitignored), one `eval_runs` row
  per full run. Copies the docs cite are frozen in `docs/results/`.

```mermaid
flowchart TD
    DS["qa_v1.jsonl and corpus"] --> ING["Ingest corpus into eval collection"]
    ING --> A["Config A - vector"]
    ING --> B["Config B - hybrid"]
    ING --> C["Config C - hybrid_rerank"]
    A --> RM["Retrieval metrics - Hit at k - MRR - nDCG"]
    B --> RM
    C --> RM
    C --> GENR["Generate answers with generator model"]
    GENR --> JM["Judge metrics - Faithfulness - Context Recall - Answer Relevancy"]
    GENR --> AB["Abstention accuracy on unanswerable questions"]
    RM --> REP["report.json and summary.md"]
    JM --> REP
    AB --> REP
    REP --> DB["Insert eval_runs row"]
    RM --> GATE{"Retrieval metrics within tolerance of baseline"}
    GATE -->|yes| PASS["CI passes"]
    GATE -->|no| FAIL["CI fails the PR"]
```

Judge metrics never run in CI, neither in the PR pipeline nor in the nightly workflow (which is
retrieval only): they need local models, and paid APIs are forbidden in tests and CI. Tests use
the fake judge.

## 7. Database

### 7.1 ER diagram

```mermaid
erDiagram
    collections ||--o{ documents : contains
    collections ||--o{ chunks : "denormalized scope"
    documents ||--o{ chunks : "split into"
    documents ||--o{ ingestion_jobs : "processed by"
    collections ||--o{ query_logs : "queried in"

    collections {
        uuid id PK
        text name UK
        regconfig ts_config
        bigint corpus_version
        timestamptz created_at
    }
    documents {
        uuid id PK
        uuid collection_id FK
        text filename
        text mime_type
        text storage_uri
        text content_sha256
        document_status status
        int version
        int page_count
        int chunk_count
        text error_message
        timestamptz created_at
        timestamptz updated_at
        timestamptz processed_at
    }
    ingestion_jobs {
        bigint id PK
        uuid document_id FK
        job_status status
        int attempts
        int max_attempts
        timestamptz run_after
        text locked_by
        timestamptz locked_at
        text last_error
        timestamptz created_at
    }
    chunks {
        uuid id PK
        uuid document_id FK
        uuid collection_id FK
        int chunk_index
        text content
        text section_path
        int page_start
        int page_end
        int token_count
        text embedding_model
        vector embedding
        regconfig ts_config
        text search_section
        text search_text
        tsvector tsv
        jsonb metadata
    }
    query_logs {
        uuid id PK
        text request_id
        uuid collection_id FK
        real embed_ms
        real vector_ms
        real lexical_ms
        real fusion_ms
        real rerank_ms
        real llm_ms
        real total_ms
        text llm_model
        int prompt_tokens
        int completion_tokens
        numeric est_cost_usd
        real top_rerank_score
        uuid_array retrieved_chunk_ids
        cache_status cache_status
        text guardrail_verdict
        boolean answerable
        text retrieval_mode
        timestamptz created_at
    }
    eval_runs {
        uuid id PK
        text git_sha
        text dataset_version
        jsonb config
        jsonb summary
        timestamptz created_at
    }
```

### 7.2 DDL

`EMBEDDING_DIM` is a setting (default 1024 for `BAAI/bge-m3`); the migration renders it into the
column type. Changing the embedding model with a different dimension requires a new migration and
a re-index.

This DDL is the logical schema at the head revision. The authoritative DDL is the hand-written
migrations: `migrations/versions/0001_initial_schema.py` and `0002_ingestion_search_text.py`
(unique file name, keyset index, app-folded search columns). It also names every primary key, foreign key and
unique constraint explicitly (`pk_<table>`, `fk_<table>_<column>_<referred>`, `uq_...`), following
the ORM naming convention. An integration drift test keeps the ORM and the migration in sync.

```sql
CREATE EXTENSION IF NOT EXISTS vector;      -- pgvector >= 0.8
-- gen_random_uuid() is built into PostgreSQL 13+; no pgcrypto needed.

-- Enums --------------------------------------------------------------------
CREATE TYPE document_status AS ENUM ('PENDING', 'PROCESSING', 'READY', 'FAILED');
CREATE TYPE job_status      AS ENUM ('QUEUED', 'RUNNING', 'SUCCEEDED', 'FAILED');
CREATE TYPE cache_status    AS ENUM ('MISS', 'EXACT_HIT', 'SEMANTIC_HIT', 'BYPASS');

-- Collections --------------------------------------------------------------
CREATE TABLE collections (
    id              uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    name            text        NOT NULL UNIQUE,
    ts_config       regconfig   NOT NULL DEFAULT 'simple',   -- simple | turkish | english
    corpus_version  bigint      NOT NULL DEFAULT 0,          -- bumped on every chunk swap / delete
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- Documents ----------------------------------------------------------------
CREATE TABLE documents (
    id              uuid            PRIMARY KEY DEFAULT gen_random_uuid(),
    collection_id   uuid            NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    filename        text            NOT NULL,
    mime_type       text            NOT NULL,
    storage_uri     text            NOT NULL,
    content_sha256  char(64)        NOT NULL,
    status          document_status NOT NULL DEFAULT 'PENDING',
    version         integer         NOT NULL DEFAULT 0,      -- incremented on each successful swap
    page_count      integer,
    chunk_count     integer,
    error_message   text,
    created_at      timestamptz     NOT NULL DEFAULT now(),
    updated_at      timestamptz     NOT NULL DEFAULT now(),
    processed_at    timestamptz,
    CONSTRAINT uq_documents_collection_sha UNIQUE (collection_id, content_sha256),
    CONSTRAINT uq_documents_collection_filename UNIQUE (collection_id, filename)  -- 0002: same name = new version
);
CREATE INDEX ix_documents_collection_status ON documents (collection_id, status);
CREATE INDEX ix_documents_collection_created ON documents (collection_id, created_at, id);  -- 0002: keyset pagination

-- Ingestion jobs (Postgres-backed queue) -----------------------------------
CREATE TABLE ingestion_jobs (
    id              bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id     uuid        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status          job_status  NOT NULL DEFAULT 'QUEUED',
    attempts        integer     NOT NULL DEFAULT 0,
    max_attempts    integer     NOT NULL DEFAULT 5,
    run_after       timestamptz NOT NULL DEFAULT now(),
    locked_by       text,
    locked_at       timestamptz,                             -- lease start
    last_error      text,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ix_ingestion_jobs_queued_run_after
    ON ingestion_jobs (run_after) WHERE status = 'QUEUED';

-- Chunks -------------------------------------------------------------------
CREATE TABLE chunks (
    id              uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     uuid        NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    collection_id   uuid        NOT NULL,                    -- deliberate denormalization: filter without JOIN (ADR-0014: PK join for tie-break only)
    chunk_index     integer     NOT NULL,
    content         text        NOT NULL,
    section_path    text,                                    -- e.g. "2 Policy > 2.3 Remote work"
    page_start      integer     NOT NULL,
    page_end        integer     NOT NULL,
    token_count     integer     NOT NULL,
    embedding_model text        NOT NULL,
    embedding       vector(1024) NOT NULL,                   -- vector(EMBEDDING_DIM)
    ts_config       regconfig   NOT NULL,                    -- copied from the collection at swap time
    search_section  text,                                    -- 0002: fold_case(section_path), ADR-0011
    search_text     text        NOT NULL,                    -- 0002: fold_case(content), ADR-0011
    tsv             tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector(ts_config, coalesce(search_section, '')), 'A') ||
                        setweight(to_tsvector(ts_config, search_text), 'B')
                    ) STORED,
    metadata        jsonb       NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT uq_chunks_document_index UNIQUE (document_id, chunk_index),
    CONSTRAINT ck_chunks_page_range CHECK (page_start >= 1 AND page_end >= page_start)
);
CREATE INDEX ix_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX ix_chunks_tsv_gin     ON chunks USING gin (tsv);
CREATE INDEX ix_chunks_collection  ON chunks (collection_id);

-- Query logs ---------------------------------------------------------------
CREATE TABLE query_logs (
    id                   uuid          PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id           text          NOT NULL,
    collection_id        uuid          REFERENCES collections(id) ON DELETE SET NULL,
    embed_ms             real,
    vector_ms            real,
    lexical_ms           real,
    fusion_ms            real,
    rerank_ms            real,
    llm_ms               real,
    total_ms             real          NOT NULL,
    llm_model            text,
    prompt_tokens        integer,
    completion_tokens    integer,
    est_cost_usd         numeric(10,6),
    top_rerank_score     real,
    retrieved_chunk_ids  uuid[],
    cache_status         cache_status  NOT NULL,
    guardrail_verdict    text          NOT NULL,             -- e.g. PASSED, BLOCKED_INPUT, NO_EVIDENCE, CITATION_FAILED
    answerable           boolean,
    retrieval_mode       text          NOT NULL,             -- vector | hybrid | hybrid_rerank
    created_at           timestamptz   NOT NULL DEFAULT now()
);
CREATE INDEX ix_query_logs_created_brin ON query_logs USING brin (created_at);

-- Eval runs ----------------------------------------------------------------
CREATE TABLE eval_runs (
    id               uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    git_sha          text        NOT NULL,
    dataset_version  text        NOT NULL,
    config           jsonb       NOT NULL,
    summary          jsonb       NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now()
);
```

### 7.3 Notes

- **HNSW supports at most 2000 dimensions** for the `vector` type. bge-m3 (1024) fits; a larger
  model would need `halfvec` or dimensionality reduction (new ADR).
- **Filtered vector search** (`WHERE collection_id = :c`) uses pgvector 0.8's
  `hnsw.iterative_scan` (set with `SET LOCAL` inside the query transaction, together with
  `hnsw.ef_search`), so a selective collection filter does not starve the top-k result.
- `chunks` contains **only chunks of READY documents** (ADR-0002), so the hot path never filters
  on `documents.status`. It joins `documents` by primary key only for the stable tie-break key
  `content_sha256` (ADR-0014). Measured at 100k chunks, that JOIN costs nothing on the vector
  query and about 0.8% on the lexical query.
- `to_tsvector(regconfig, text)` is immutable, which is what allows the generated `tsv` column to
  use the per-row `ts_config`. The lexical query uses the same config, and folds the query with
  the same `fold_case` as the indexed text (ADR-0011):
  `tsv @@ websearch_to_tsquery(:ts_config, fold_case(:q))` ranked by `ts_rank_cd`. Postgres'
  own lower-casing follows the database locale and maps "IŞIK" to "işik", so it cannot be
  relied on for Turkish.
- Example reporting queries:

```sql
-- P95 total latency and cache hit rate over the last 24h
SELECT
    percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms)                AS p95_total_ms,
    avg((cache_status IN ('EXACT_HIT', 'SEMANTIC_HIT'))::int)::numeric   AS cache_hit_rate,
    sum(est_cost_usd)                                                    AS cost_usd
FROM query_logs
WHERE created_at >= now() - interval '24 hours';
```

## 8. Redis

Redis holds only derived, expendable data; Postgres is the source of truth (ADR-0006). The
Redis Query Engine creates indexes on **database 0 only**, so `REDIS_URL` must name db 0.
`maxmemory 256mb` with `volatile-lru` (docker-compose, `REDIS_MAXMEMORY`): every key has a TTL.

| Key | Type | Content | TTL |
|---|---|---|---|
| `cache:exact:{coll}:{cv}:{fp}:{mode}:{lang}:{sha256(cache_normalize(q))}` | STRING | answer JSON (~1.8 KB) | 24 h |
| `cache:sem:{uuid}` | HASH | tags `coll cv fp mode lang sig`, `sig_text`, `query`, `payload` (answer JSON), `embedding` (FLOAT32 bytes), `created_at` (~7.5 KB, ~13.4 KB with its index share) | 24 h |
| `rl:{client}:{window_start}` | STRING | counter via `INCR` + `EXPIRE NX` in `MULTI/EXEC` (ADR-0015) | window + 1 s |

`cv` = `corpus_version` (read from Postgres on every query), `fp` = answer fingerprint (LLM,
reranker, embedding model and revision, prompt version), `lang` = question language.

Semantic cache index:

```
FT.CREATE idx:semcache ON HASH PREFIX 1 cache:sem:
  SCHEMA
    coll TAG  cv TAG  fp TAG  mode TAG  lang TAG  sig TAG
    embedding VECTOR HNSW 6 TYPE FLOAT32 DIM 1024 DISTANCE_METRIC COSINE
```

Created idempotently at startup (`FT.INFO`, else `FT.CREATE`; a DIM mismatch disables L2 with an
error log). Lookup (DIALECT 2): `KNN 5` pre-filtered by the scope tags, sorted by distance; the
hit is the nearest result with `similarity = 1 - distance >= CACHE_SIMILARITY_THRESHOLD` **and**
the question's signature (numbers, dates; negation and direction behind flags). Tag values are
hex, digits, `_` and lowercase letters only, so no escaping is needed. `CACHE_SEMANTIC_MODE`
(`off` | `shadow` | `on`, default `shadow`) decides whether a hit is served or only logged.

## 9. Configuration (selected settings)

| Setting | Default | Used by |
|---|---|---|
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-m3` / `1024` | embeddings, migration |
| `RERANKER_MODEL` / `RERANKER_REVISION` | `Alibaba-NLP/gte-multilingual-reranker-base` / `9ba3cad…` (ADR-0012) | reranker |
| `RERANKER_MAX_LENGTH` | 512 (query + passage tokens; 256 truncates chunks, ADR-0012) | reranker |
| `LLM_PROVIDER` / `LLM_MODEL` | `ollama` in dev; empty `LLM_MODEL` = provider default (`OLLAMA_LLM_MODEL` `qwen3.5:4b`, ADR-0007) | generation |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` | 120 / 3 (429/5xx/529, backoff + jitter) | LLM adapters |
| `OLLAMA_NUM_CTX` / `OLLAMA_THINK` | 8192 / false | Ollama adapter |
| `JUDGE_PROVIDER` / `JUDGE_MODEL` | `fake` in tests/CI, `ollama` + `gemma3:12b` for eval runs; must differ from the generator (ADR-0016) | evals |
| `VECTOR_TOP_K` / `LEXICAL_TOP_K` | 50 / 50 | retrieval |
| `RRF_K` / `FUSION_TOP_K` / `RERANK_TOP_K` | 60 / 20 / 5; `RERANK_TOP_K <= FUSION_TOP_K` | retrieval |
| `LEXICAL_MATCH` | `any` (OR of query terms; `all` = AND, for measurement) | lexical search |
| `RERANK_CONCURRENCY` | small integer, semaphore size | reranker |
| `EVIDENCE_THRESHOLD` | 0.40 on the sigmoid of the rerank logit; calibrated for `EVIDENCE_THRESHOLD_CALIBRATED_FOR` (ADR-0005) | evidence gate |
| `INJECTION_THRESHOLD` / `INJECTION_CLASSIFIER_ENABLED` | 0.8 / false | input guard |
| `CITATION_MIN_RATIO` / `CITATION_MIN_QUOTE_CHARS` | 90 (rapidfuzz `partial_ratio`) / 12 | citation verifier |
| `CACHE_SEMANTIC_MODE` | `shadow` (`off` / `shadow` / `on`; ADR-0006) | L2 cache |
| `CACHE_SIMILARITY_THRESHOLD` | 0.95 (no zero-false-hit threshold below 0.99 exists without the signature flags, ADR-0006) | L2 cache |
| `CACHE_NEGATION_SIGNATURE` / `CACHE_DIRECTION_SIGNATURE` | false / false | L2 signature |
| `CACHE_TTL_SECONDS` | 86400 | L1/L2 cache |
| `DEVICE` / `EMBEDDING_DEVICE` / `RERANKER_DEVICE` | `cpu`; `auto` = CUDA if available; per-model overrides | local models |
| `CUDA_FP16` | true: float16 on CUDA, float32 always on CPU (ADR-0012) | local models |
| `REDIS_SOCKET_TIMEOUT_SECONDS` / `REDIS_RETRY_AFTER_SECONDS` | 0.5 / 5 (circuit: skip Redis after an error) | cache, rate limiter |
| `API_KEYS` / `ADMIN_API_KEYS` | empty = auth off with a warning (dev/test); required in staging/prod (ADR-0015) | API |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | 60 / 60 per client, fixed window (ADR-0015) | API |
| `QUERY_LOG_MODE` / `QUERY_LOG_HASH_KEY` | `full` (`hash` recommended in production; needs the key) / empty | query_logs |
| `QUERY_LOG_QUEUE_SIZE` / `QUERY_LOG_BATCH_SIZE` / `QUERY_LOG_FLUSH_SECONDS` | 1000 / 50 / 1.0 | background log writer (ADR-0008) |
| `LLM_PRICES_PATH` | `config/llm_prices.yaml` | cost estimate |
| `CHUNK_TARGET_TOKENS` / `CHUNK_OVERLAP_RATIO` | 450 / 0.15 | chunker |
| `JOB_LEASE_SECONDS` / `JOB_MAX_ATTEMPTS` | lease length / 5 | worker |
| `MAX_QUERY_CHARS` | input guard limit | input guard |
| `EVAL_GATE_HIT5_FAIL_DROP` | 0.04, fails when the Hit@5 drop is >= this value | CI retrieval gate |
| `EVAL_GATE_MRR_MAX_DROP` | 0.025, fails when the MRR drop is > this value (0.5/20 answerable) | CI retrieval gate |
