"""Readiness: are the dependencies the API needs reachable right now?

Checks are injected as plain async callables. The service has no knowledge of Postgres or Redis
and can be tested with stubs. Every check runs concurrently, under its own timeout.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.core.logging import get_logger
from documind.repositories.health import check_pgvector, ping_postgres

type ReadinessCheck = Callable[[], Awaitable[object]]

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    ok: bool
    latency_ms: float
    error: str | None = None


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
        try:
            async with asyncio.timeout(self._timeout):
                await check()
        except TimeoutError:
            error = f"timeout after {self._timeout:g}s"
        except Exception as exc:
            # Only the exception type leaves the process; the details are logged.
            error = type(exc).__name__
            logger.warning("readiness_check_failed", check=name, exc_info=exc)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return CheckResult(name=name, ok=error is None, latency_ms=latency_ms, error=error)


def default_checks(
    session_factory: async_sessionmaker[AsyncSession], redis: Redis
) -> dict[str, ReadinessCheck]:
    """The production checks: Postgres, the pgvector extension, Redis."""

    async def postgres() -> None:
        async with session_factory() as session:
            await ping_postgres(session)

    async def pgvector() -> None:
        async with session_factory() as session:
            await check_pgvector(session)

    async def redis_ping() -> None:
        await redis.ping()

    return {"postgres": postgres, "pgvector": pgvector, "redis": redis_ping}
