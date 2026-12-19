from __future__ import annotations

import asyncio
import time

from documind.repositories.health import parse_version
from documind.services.readiness import ReadinessService


async def ok() -> None:
    return None


async def boom() -> None:
    msg = "connection refused: secret-host:5432"
    raise ConnectionError(msg)


async def hang() -> None:
    await asyncio.sleep(10)


async def test_all_checks_ok_means_ready() -> None:
    report = await ReadinessService({"a": ok, "b": ok}, timeout_seconds=1).run()
    assert report.ready
    assert [c.name for c in report.checks] == ["a", "b"]


async def test_failure_is_reported_by_type_only() -> None:
    report = await ReadinessService({"db": boom, "cache": ok}, timeout_seconds=1).run()
    assert not report.ready
    failed = {c.name: c for c in report.checks}["db"]
    assert failed.error == "ConnectionError"
    assert "secret-host" not in (failed.error or "")


async def test_hanging_check_times_out_and_checks_run_concurrently() -> None:
    started = time.perf_counter()
    report = await ReadinessService(
        {"slow1": hang, "slow2": hang, "fast": ok}, timeout_seconds=0.2
    ).run()
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0  # two 0.2 s timeouts in parallel, not in sequence
    errors = {c.name: c.error for c in report.checks}
    assert errors["slow1"] == errors["slow2"] == "timeout after 0.2s"
    assert errors["fast"] is None


def test_parse_version() -> None:
    assert parse_version("0.8.0") == (0, 8, 0)
    assert parse_version("0.10.1") > (0, 8)
    assert parse_version("0.7.4") < (0, 8)
