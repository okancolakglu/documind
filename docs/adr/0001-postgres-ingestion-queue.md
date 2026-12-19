# ADR-0001: Postgres-backed ingestion queue with SKIP LOCKED

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0002](0002-atomic-chunk-swap.md), [architecture.md §4](../architecture.md#4-ingestion)

## Context

Ingestion (parse → chunk → embed → index) takes seconds to minutes per document and must not run
in the request path. Jobs must survive API/worker restarts, be retried on transient failures, and
never be lost or processed twice concurrently. Creating a document and enqueuing its job are two
writes. If they go to two different systems (DB + broker), one can succeed while the other fails
(the **dual-write problem**). The project should not need extra infrastructure that the core
requirements do not justify.

## Decision

Use a Postgres table `ingestion_jobs` as the queue, consumed by a **separate worker process**.

- **Enqueue atomically:** the `documents` row (`PENDING`) and the `ingestion_jobs` row (`QUEUED`)
  are inserted in **one transaction** (outbox semantics: the job exists if and only if the
  document exists).
- **Claim:** the worker claims one job at a time:

  ```sql
  WITH next AS (
      SELECT id FROM ingestion_jobs
      WHERE (status = 'QUEUED' AND run_after <= now())
         OR (status = 'RUNNING' AND locked_at < now() - make_interval(secs => :lease_seconds))
      ORDER BY run_after
      LIMIT 1
      FOR UPDATE SKIP LOCKED
  )
  UPDATE ingestion_jobs j
  SET status = 'RUNNING', locked_by = :worker_id, locked_at = now(), attempts = j.attempts + 1
  FROM next WHERE j.id = next.id
  RETURNING j.*;
  ```

  In the same transaction the document is set to `PROCESSING`.
- **Lease:** `locked_at` is a lease. A job that stays `RUNNING` longer than `JOB_LEASE_SECONDS`
  (e.g. the worker crashed) is reclaimed by any worker. Long jobs renew the lease by updating
  `locked_at`.
- **Retry:** on a retryable error the job goes back to `QUEUED` with
  `run_after = now() + base * 2^attempts` (capped, with jitter) and `last_error` set. After
  `max_attempts` the job becomes `FAILED` and the document becomes `FAILED` with
  `error_message`.
- **State machines:**
  - Document: `PENDING → PROCESSING → READY | FAILED`
  - Job: `QUEUED → RUNNING → SUCCEEDED | FAILED` (retry = `RUNNING → QUEUED`)
- **Idempotency:** the final chunk swap (ADR-0002) is idempotent (delete + insert per document),
  so a job that is reclaimed after a crash and runs again produces the same result.
- A partial index `ON ingestion_jobs (run_after) WHERE status = 'QUEUED'` keeps polling cheap.

## Alternatives considered

| Alternative | Why not |
|---|---|
| FastAPI `BackgroundTasks` | Runs in the API process: jobs are lost on restart/deploy, no retry, no backoff, no visibility, competes with request handling for CPU. |
| Redis queue (RQ/Celery/arq) | Dual write between Postgres and Redis: a document can exist without a job or the reverse. Fixing that needs an outbox anyway, and it adds a broker to operate. |
| Kafka / RabbitMQ | Operationally heavy for the expected throughput (documents per minute, not per millisecond). |

## Consequences

**Positive**

- Exactly one source of truth; enqueue is transactional with the domain write.
- Restart-safe, retryable, observable with plain SQL (`SELECT status, count(*) …`).
- No extra infrastructure; tested with the same testcontainers Postgres.

**Negative / costs**

- Polling adds small latency (seconds) and constant light DB load. `LISTEN/NOTIFY` can be added
  later as a wake-up hint without changing the semantics.
- Throughput is limited by Postgres row locking; fine for this scale, not for millions of
  jobs per hour.
- At-least-once execution: processing must be idempotent (guaranteed by ADR-0002).

## Verification

- Integration tests: two concurrent workers never claim the same job; a job with an expired lease
  is reclaimed; backoff schedules `run_after` correctly; `max_attempts` leads to `FAILED`.
- A failure injected between document insert and job insert leaves neither row.

## Revisit when

Ingestion throughput or fan-out (multiple consumers per event) exceeds what a single table queue
can serve.
