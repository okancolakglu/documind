"""Drift test: the ORM models and the hand-written migration must describe the same schema.

Alembic's autogenerate comparison runs between ``Base.metadata`` and a database migrated to head.
A narrow, explicit list of known differences is ignored, each with its reason. Any other
difference fails the test. That covers a column added to the ORM but not to the migration (or
the reverse), a changed type, nullability, index or constraint.
"""

from __future__ import annotations

from typing import Any

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from documind.models import Base

# (diff kind, table, object name). Keep this list short and give every entry a reason.
IGNORED_DIFFS: dict[tuple[str, str, str], str] = {}


def _key(diff: Any) -> tuple[str, str, str]:
    """Normalise one alembic diff entry to (kind, table, name)."""
    if isinstance(diff, list):  # column-level modifications come wrapped in a list
        diff = diff[0]
    kind = diff[0]
    if kind in {"add_index", "remove_index"}:
        return kind, diff[1].table.name, diff[1].name
    if kind in {"add_constraint", "remove_constraint", "add_fk", "remove_fk"}:
        return kind, diff[1].table.name, diff[1].name or ""
    if kind in {"add_table", "remove_table"}:
        return kind, diff[1].name, ""
    if kind in {"add_column", "remove_column"}:
        return kind, diff[2], diff[3].name
    if kind.startswith("modify_"):
        return kind, diff[2], diff[3]
    return kind, "", repr(diff)


def _compare(sync_conn: Connection) -> list[Any]:
    context = MigrationContext.configure(sync_conn, opts={"compare_type": True})
    return list(compare_metadata(context, Base.metadata))


async def test_orm_matches_migrated_schema(migrated_database_url: str) -> None:
    engine = create_async_engine(migrated_database_url)
    try:
        async with engine.connect() as conn:
            diffs = await conn.run_sync(_compare)
    finally:
        await engine.dispose()

    unexpected = [diff for diff in diffs if _key(diff) not in IGNORED_DIFFS]
    assert unexpected == [], "ORM and migration disagree:\n" + "\n".join(map(repr, unexpected))


def test_every_ignored_diff_has_a_reason() -> None:
    assert all(reason.strip() for reason in IGNORED_DIFFS.values())
