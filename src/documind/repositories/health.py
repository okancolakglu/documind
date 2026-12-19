"""SQL used by readiness checks."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# hnsw.iterative_scan (filtered vector search, ADR-0004) needs pgvector 0.8.
MIN_PGVECTOR_VERSION = (0, 8)


async def ping_postgres(session: AsyncSession) -> None:
    await session.execute(text("SELECT 1"))


async def pgvector_version(session: AsyncSession) -> str | None:
    """Installed pgvector version, or None if the extension is missing."""
    version = await session.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )
    return None if version is None else str(version)


async def current_schema_revisions(session: AsyncSession) -> tuple[str, ...] | None:
    """Revisions recorded in ``alembic_version``.

    Returns None if the table does not exist, and an empty tuple if it exists but is empty (for
    example after ``alembic downgrade base``).
    """
    exists = await session.scalar(text("SELECT to_regclass('alembic_version') IS NOT NULL"))
    if not exists:
        return None
    rows = await session.scalars(text("SELECT version_num FROM alembic_version ORDER BY 1"))
    return tuple(str(row) for row in rows)


def parse_version(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in version.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def meets_min_version(version: str, minimum: tuple[int, ...]) -> bool:
    """Pure comparison: "0.10.1" >= (0, 8) is True, "0.7.4" >= (0, 8) is False."""
    parsed = parse_version(version)
    width = max(len(parsed), len(minimum))
    return parsed + (0,) * (width - len(parsed)) >= minimum + (0,) * (width - len(minimum))
