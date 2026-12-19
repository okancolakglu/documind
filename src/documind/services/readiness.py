"""Readiness: are the dependencies the API needs reachable and compatible right now?

Checks are injected as plain async callables. The service has no knowledge of Postgres or Redis
and can be tested with stubs. Every check runs concurrently, under its own timeout.

A check may return ``details`` (safe, small key/value pairs) that appear in the response. A
check that fails in an expected, explainable way raises ``ReadinessCheckError``: its message and
details are returned to the caller. Any other exception is reported by type name only, and its
details go to the logs.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.logging import get_logger
from documind.repositories.health import (
    MIN_PGVECTOR_VERSION,
    current_schema_revisions,
    meets_min_version,
    pgvector_version,
    ping_postgres,
)

type CheckDetails = Mapping[str, str | None]
type ReadinessCheck = Callable[[], Awaitable[CheckDetails | None]]

logger = get_logger(__name__)


class ReadinessCheckError(Exception):
    """An expected readiness failure whose message and details are safe to expose."""

    def __init__(self, message: str, details: CheckDetails | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    ok: bool
    latency_ms: float
    error: str | None = None
    details: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReadinessReport:
    checks: tuple[CheckResult, ...]

    @property
    def ready(self) -> bool:
        return all(check.ok for check in self.checks)


class ReadinessService:
    def __init__(self, checks: Mapping[str, ReadinessCheck], timeout_seconds: float) -> None:
        self._checks = dict(checks)
        self._timeout = timeout_seconds

    async def run(self) -> ReadinessReport:
        results = await asyncio.gather(
            *(self._run_one(name, check) for name, check in self._checks.items())
        )
        return ReadinessReport(checks=tuple(results))

    async def _run_one(self, name: str, check: ReadinessCheck) -> CheckResult:
        started = time.perf_counter()
        error: str | None = None
        details: dict[str, str | None] = {}
        try:
            async with asyncio.timeout(self._timeout):
                details = dict(await check() or {})
        except TimeoutError:
            error = f"timeout after {self._timeout:g}s"
        except ReadinessCheckError as exc:
            error, details = exc.message, exc.details
            logger.warning("readiness_check_failed", check=name, reason=exc.message, **details)
        except Exception as exc:
            # Only the exception type leaves the process; the details are logged.
            error = type(exc).__name__
            logger.warning("readiness_check_failed", check=name, exc_info=exc)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return CheckResult(
            name=name, ok=error is None, latency_ms=latency_ms, error=error, details=details
        )


def evaluate_schema_revision(expected: str, found: tuple[str, ...] | None) -> CheckDetails:
    """Pure comparison of the code's Alembic head with the database (ADR-0009).

    Returns the details on a match. Raises ``ReadinessCheckError`` on a mismatch, an empty
    version table or a missing version table.
    """
    found_text = ",".join(found) if found else None
    details = {"expected": expected, "found": found_text}
    if found is None:
        raise ReadinessCheckError("alembic_version table not found; run migrations", details)
    if not found:
        raise ReadinessCheckError("no schema revision recorded; run migrations", details)
    if found != (expected,):
        raise ReadinessCheckError("schema revision mismatch", details)
    return details


def evaluate_pgvector_version(version: str | None) -> CheckDetails:
    """pgvector must be installed and >= 0.8: Phase 3 needs hnsw.iterative_scan (ADR-0004)."""
    required = ">=" + ".".join(map(str, MIN_PGVECTOR_VERSION))
    details = {"version": version, "required": required}
    if version is None:
        raise ReadinessCheckError("pgvector extension is not installed", details)
    if not meets_min_version(version, MIN_PGVECTOR_VERSION):
        raise ReadinessCheckError("pgvector is too old", details)
    return details


async def verify_schema_revision(
    session_factory: async_sessionmaker[AsyncSession], expected: str
) -> CheckDetails:
    """Shared by /ready and the worker's startup check (ADR-0009)."""
    async with session_factory() as session:
        found = await current_schema_revisions(session)
    return evaluate_schema_revision(expected, found)


def default_checks(
    session_factory: async_sessionmaker[AsyncSession],
    redis: Redis,
    expected_schema_revision: str,
) -> dict[str, ReadinessCheck]:
    """The production checks: Postgres, the pgvector extension, schema revision, Redis."""

    async def postgres() -> None:
        async with session_factory() as session:
            await ping_postgres(session)

    async def pgvector() -> CheckDetails:
        async with session_factory() as session:
            return evaluate_pgvector_version(await pgvector_version(session))

    async def schema() -> CheckDetails:
        return await verify_schema_revision(session_factory, expected_schema_revision)

    async def redis_ping() -> None:
        await redis.ping()

    return {"postgres": postgres, "pgvector": pgvector, "schema": schema, "redis": redis_ping}
