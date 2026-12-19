# ADR-0001: Postgres-backed ingestion queue with SKIP LOCKED

- **Status:** Accepted (amended in Phase 2: separate reclaim step, fencing, poison pill)
- **Date:** 2026-12-19
- **Related:** [ADR-0002](0002-atomic-chunk-swap.md), [ADR-0009](0009-readiness-checks-schema-version.md), [architecture.md §4](../architecture.md#4-ingestion)

## Context

Ingestion (parse → chunk → embed → index) takes seconds to minutes per document and must not run
in the request path. Jobs must survive API and worker restarts and be retried on transient
failures. They must never be lost, and never be processed twice at the same time. Creating a
document and enqueuing its job are two writes. If they go to two different systems (DB +
broker), one can succeed while the other fails: the **dual-write problem**. The project should
not need infrastructure that the core requirements do not justify.

## Decision

Use a Postgres table `ingestion_jobs` as the queue, consumed by a **separate worker process**
(`python -m documind.workers.ingestion_worker`). Any number of workers may run.

- **Enqueue atomically.** The `documents` row and the `ingestion_jobs` row (`QUEUED`) are
  written in **one transaction**. This gives outbox semantics: the job exists if and only if the
  document change exists. A new version of an existing file (same name, new content) updates
  the document row and enqueues a new job in the same way.
- **Claim.** A worker claims one due job. The inner `SELECT … FOR UPDATE SKIP LOCKED` makes
  concurrent workers skip each other's rows instead of waiting on them:

  ```sql
  UPDATE ingestion_jobs
  SET status = 'RUNNING', locked_by = :worker, locked_at = now(), attempts = attempts + 1
  WHERE id = (
      SELECT id FROM ingestion_jobs
      WHERE status = 'QUEUED' AND run_after <= now()
      ORDER BY run_after
      FOR UPDATE SKIP LOCKED
      LIMIT 1
  )
  RETURNING id, document_id, attempts, max_attempts, locked_by;
  ```

  In the same transaction a `PENDING` document becomes `PROCESSING`. A `READY` document that is
  being re-indexed stays `READY` and keeps serving its old chunks (ADR-0002).
- **Lease, heartbeat and reclaim.** `locked_at` is a lease. While processing, a heartbeat task
  renews it every `JOB_LEASE_SECONDS / 3`. Before each claim, a worker runs a **separate
  reclaim step**: `RUNNING` jobs whose lease is older than `JOB_LEASE_SECONDS` (their worker
  crashed or hung) go back to `QUEUED`. Keeping reclaim out of the claim query keeps the claim
  simple. It also lets a reclaim decide between "retry" and "give up" (the poison pill below).
- **Poison pill.** A job that kills its worker every time (out-of-memory on a huge PDF, a
  native-library crash) never reaches the retry code. Its lease simply expires. So reclaim
  checks the attempts: a reclaimed job with `attempts >= max_attempts` becomes `FAILED`
  instead of `QUEUED`, with `last_error = 'lease expired after attempt N …'`. On first
  ingestion its document becomes `FAILED` too. Without this rule such a job would crash
  workers forever.
- **Fencing.** A worker that lost its lease (it was paused, its job was reclaimed, and another
  worker now owns the job) must not overwrite the new owner's work. Every state change a worker
  makes is fenced on ownership:
  `UPDATE ingestion_jobs … WHERE id = :id AND locked_by = :me AND status = 'RUNNING'`.
  In the final swap (ADR-0002) this update runs inside the swap transaction. Zero affected rows
  raises `LeaseLostError`, and the whole transaction, chunks included, is rolled back.
  `locked_by` is a random per-process worker id, so it works as a fencing token.
- **Retry.** On a transient error the job goes back to `QUEUED` with
  `run_after = now() + d`, where `c = min(JOB_BACKOFF_MAX_SECONDS, base · 2^attempts)` and
  `d ∈ [c/2, c]` ("equal jitter", so jobs that failed together do not retry in lock-step). The
  error is stored in `last_error`. After `max_attempts` the job becomes `FAILED`. A document on
  first ingestion becomes `FAILED` with `error_message`. A failed re-index leaves a `READY`
  document as it is, and the error is visible in `latest_job.last_error`.
- **Permanent errors** (`PermanentIngestionError`: corrupt, encrypted or text-less PDF, invalid
  UTF-8) fail at once, without retries. Retrying them would only waste attempts.
- **State machines:**
  - Document: `PENDING → PROCESSING → READY | FAILED` (retry: `PROCESSING → PENDING`; re-index:
    `READY → READY`)
  - Job: `QUEUED → RUNNING → SUCCEEDED | FAILED` (retry or reclaim: `RUNNING → QUEUED`)
- **Idempotency.** The final chunk swap (ADR-0002) deletes and inserts per document, so a job
  that is reclaimed and runs again produces the same result.
- **Lock order.** Every transaction that touches a document and its job locks the document row
  first: swap, failure marking, upload of a new version and DELETE. Same order, no deadlock.
- **Graceful shutdown.** On SIGTERM or SIGINT the worker finishes the current job and exits
  (compose `stop_grace_period: 60s`). On Windows, where the event loop has no
  `add_signal_handler`, it falls back to `signal.signal` plus `loop.call_soon_threadsafe`. A job
  that outlives the grace period is recovered by the lease.
- **Startup schema check.** Before claiming anything, the worker runs the same
  `evaluate_schema_revision` check as `/ready` (ADR-0009). On a mismatch it exits with code 1:
  a worker built for another schema must not write chunks.
- A partial index `ON ingestion_jobs (run_after) WHERE status = 'QUEUED'` keeps polling cheap.

## Alternatives considered

| Alternative | Why not |
|---|---|
| FastAPI `BackgroundTasks` | Runs in the API process. Jobs are lost on restart or deploy; there is no retry, no backoff and no visibility; and it competes with request handling for CPU. |
| Redis queue (RQ/Celery/arq) | Dual write between Postgres and Redis: a document can exist without a job, or the reverse. Fixing that needs an outbox anyway, and it adds a broker to operate. |
| Kafka / RabbitMQ | Operationally heavy for the expected throughput (documents per minute, not per millisecond). |
| Reclaim inside the claim query (`OR (status='RUNNING' AND locked_at < …)`) | Shorter, but a reclaimed job is then claimed again unconditionally, so it cannot express the poison-pill rule. |
| Advisory locks instead of row status | Locks vanish with the session, so job history and visibility are lost; and there is still no fencing. |

## Consequences

**Positive**

- One source of truth; enqueueing is transactional with the domain write.
- Restart-safe, retryable and observable with plain SQL (`SELECT status, count(*) …`).
- A crashed worker delays a job by at most one lease, and a zombie worker cannot corrupt data.
- No extra infrastructure; tested against the same testcontainers Postgres.

**Negative / costs**

- Polling adds a small latency (`WORKER_POLL_INTERVAL_SECONDS`) and constant light DB load.
  `LISTEN/NOTIFY` can be added later as a wake-up hint without changing the semantics.
- Throughput is limited by Postgres row locking: fine for this scale, not for millions of jobs
  per hour.
- Execution is at-least-once, so processing must be idempotent (ADR-0002). A job whose worker
  is alive but slower than the lease is processed twice. The fence makes the second write lose
  rather than corrupt anything, but the work is wasted, so the lease must be well above the
  heartbeat interval.

## Verification

Integration tests (`tests/integration/test_ingestion_queue.py`):

- 20 jobs with 3 concurrent workers (separate connection pools): every job `SUCCEEDED` with
  `attempts = 1`; each document processed exactly once; `corpus_version = 20`.
- Lease: a claimed job whose worker "crashed" is reclaimed and finished by another worker
  (`attempts = 2`).
- Fencing: a zombie's swap raises `LeaseLostError`, writes no chunks, leaves the job `RUNNING`
  for the new owner, and its heartbeat reports the lease as lost.
- Poison pill: after `max_attempts` crashes, reclaim marks the job and the document `FAILED`;
  during a re-index the document stays `READY`.
- Retry: `QUEUED (1) → QUEUED (2) → FAILED (3)` with `run_after` in the future, then document
  `FAILED`. A corrupt PDF fails after one attempt.
- Startup: a worker started against schema revision `0001` exits with code 1 and claims
  nothing.

## Revisit when

Ingestion throughput or fan-out (several consumers per event) exceeds what a single table queue
can serve.
