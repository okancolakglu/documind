from __future__ import annotations

import random
import uuid
from datetime import UTC, datetime

import pytest

from documind.core.errors import InvalidInputError
from documind.repositories.health import meets_min_version
from documind.services.ingestion.backoff import retry_delay
from documind.services.pagination import Cursor, Page
from documind.services.readiness import ReadinessCheckError, evaluate_pgvector_version


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("0.8.0", True),
        ("0.8", True),
        ("0.10.1", True),  # numeric, not lexicographic: 10 > 8
        ("1.0.0", True),
        ("0.7.4", False),
        ("0.5.1", False),
        ("0.8.0-dev", True),
    ],
)
def test_pgvector_minimum_version(version: str, expected: bool) -> None:
    assert meets_min_version(version, (0, 8)) is expected


def test_pgvector_check_reports_missing_and_old_versions() -> None:
    assert evaluate_pgvector_version("0.8.1") == {"version": "0.8.1", "required": ">=0.8"}
    with pytest.raises(ReadinessCheckError, match="too old"):
        evaluate_pgvector_version("0.7.4")
    with pytest.raises(ReadinessCheckError, match="not installed"):
        evaluate_pgvector_version(None)


def test_backoff_grows_exponentially_with_bounded_jitter() -> None:
    rng = random.Random(7)  # noqa: S311 - deterministic jitter for the test
    for attempts, ceiling in [(1, 10), (2, 20), (3, 40), (10, 600)]:
        delays = [
            retry_delay(attempts, base_seconds=5, max_seconds=600, rng=rng) for _ in range(200)
        ]
        assert all(ceiling / 2 <= d <= ceiling for d in delays)
        assert max(delays) - min(delays) > ceiling / 10  # jitter actually spreads retries


def test_cursor_round_trip_and_rejects_garbage() -> None:
    key = (datetime(2026, 12, 19, 10, 30, tzinfo=UTC), uuid.uuid4())
    assert Cursor.decode(Cursor(key).encode()).key == key
    with pytest.raises(InvalidInputError):
        Cursor.decode("not-a-cursor")


def test_page_uses_the_extra_row_to_decide_next_cursor() -> None:
    rows = [(datetime(2026, 1, i, tzinfo=UTC), uuid.UUID(int=i)) for i in range(1, 4)]
    full = Page.from_items(rows, 2, key=lambda r: r)
    assert full.items == rows[:2]
    assert full.next_cursor is not None
    assert Cursor.decode(full.next_cursor).key == rows[1]
    last = Page.from_items(rows[:2], 2, key=lambda r: r)
    assert last.next_cursor is None
