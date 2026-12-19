from __future__ import annotations

import asyncio
import time

import pytest

from documind.repositories.health import parse_version
from documind.services.readiness import (
    ReadinessCheckError,
    ReadinessService,
    evaluate_schema_revision,
)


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


# ------------------------------------------------------------------ details and schema (ADR-0009)


async def test_successful_check_details_are_reported() -> None:
    async def with_details() -> dict[str, str | None]:
        return {"version": "0.8.0"}

    report = await ReadinessService({"pgvector": with_details}, timeout_seconds=1).run()
    assert report.checks[0].details == {"version": "0.8.0"}


async def test_expected_failure_exposes_message_and_details() -> None:
    async def mismatch() -> None:
        raise ReadinessCheckError("schema revision mismatch", {"expected": "a", "found": "b"})

    check = (await ReadinessService({"schema": mismatch}, timeout_seconds=1).run()).checks[0]
    assert not check.ok
    assert check.error == "schema revision mismatch"
    assert check.details == {"expected": "a", "found": "b"}


def test_schema_revision_match() -> None:
    assert evaluate_schema_revision("0001", ("0001",)) == {"expected": "0001", "found": "0001"}


@pytest.mark.parametrize(
    ("found", "message", "found_text"),
    [
        (None, "alembic_version table not found", None),
        ((), "no schema revision recorded", None),
        (("deadbeef",), "schema revision mismatch", "deadbeef"),
        (("0000",), "schema revision mismatch", "0000"),
        (("0001", "0002"), "schema revision mismatch", "0001,0002"),
    ],
)
def test_schema_revision_problems_fail(
    found: tuple[str, ...] | None, message: str, found_text: str | None
) -> None:
    with pytest.raises(ReadinessCheckError, match=message) as info:
        evaluate_schema_revision("0001", found)
    assert info.value.details == {"expected": "0001", "found": found_text}
