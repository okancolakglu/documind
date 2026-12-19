# ADR-0009: Readiness includes a schema-version check

- **Status:** Accepted
- **Date:** 2026-12-19
- **Related:** [ADR-0001](0001-postgres-ingestion-queue.md), [ADR-0002](0002-atomic-chunk-swap.md)

## Context

In Phase 1, `docker compose up` attached to a Postgres volume owned by an unrelated project.
That database had a different schema but happened to record the Alembic revision `0001`. The
`migrate` service therefore treated it as up to date and applied nothing. `/ready` still
returned 200, because Postgres answered and pgvector was installed. The API would have served
traffic against the wrong schema and failed only on the first real query.

The same failure happens in normal operation when a new release is deployed before its
migrations ran, or an old release keeps running after a newer migration.

## Decision

`GET /ready` gets a fourth check, **`schema`**:

- The **expected** revision is the single Alembic head of the migration scripts shipped with the
  code. It is read **once in the lifespan** from `ALEMBIC_CONFIG` (default `alembic.ini`). If the
  scripts are missing or have more than one head, startup fails, which is better than an
  unverifiable readiness result.
- On **every readiness call**, the **found** revision is read from `alembic_version`. The SQL
  lives in `repositories/health.py`; the comparison is a pure function in
  `services/readiness.py`.
- The check **fails** (endpoint → 503) when the table does not exist, when it is empty (for
  example after `downgrade base`), or when its contents differ from `(expected,)`.
- The response carries both values:
  `"schema": {"ok": false, "error": "schema revision mismatch", "details": {"expected": "0001", "found": "deadbeef"}}`.
  Revision ids are not secrets, so they are safe to expose. Other checks still expose only the
  exception type.

The compose project is also renamed to `documind-rag`, so this stack can no longer share volumes
with another `documind` project.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Check only once at startup | A migration (or a downgrade) applied while the API runs would go unnoticed; the per-call cost is one PK-sized read. |
| Run migrations inside the API lifespan | Several replicas would race to migrate, and the API would need DDL rights. A one-shot `migrate` job is the standard pattern. |
| Accept "DB revision is newer than code" | A rolling deploy could allow that, but only with migrations written to be backward compatible. Until we commit to that discipline, an exact match is the safe default. |
| Compare the schema itself (tables, columns) | That is what the drift test does in CI; at runtime the revision id is a cheap, sufficient proxy. |

## Consequences

**Positive**

- A wrong, unmigrated or newer database takes the instance out of rotation, and the response
  says why.
- The Phase 1 incident is covered by an integration test.

**Negative / costs**

- One extra small query per readiness probe.
- Strict equality makes zero-downtime deploys with schema changes harder. Revisit if we adopt
  expand/contract migrations.

## Verification

- Unit: `evaluate_schema_revision` for match, mismatch, empty and missing table. The API exposes
  `details` in the 503 body.
- Integration: 200 on the current schema, 503 after `alembic downgrade base`, and 503 with a fake
  revision in `alembic_version`.

## Revisit when

We need rolling deployments across schema changes (expand/contract migrations).
