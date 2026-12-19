"""SQL used by readiness checks."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from documind.core.errors import DependencyUnavailableError

# hnsw.iterative_scan (filtered vector search, ADR-0004) needs pgvector 0.8.
MIN_PGVECTOR_VERSION = (0, 8)


async def ping_postgres(session: AsyncSession) -> None:
    await session.execute(text("SELECT 1"))


async def check_pgvector(session: AsyncSession) -> str:
    """Return the installed pgvector version, or raise if it is missing or too old."""
    version = await session.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )
    if version is None:
        msg = "pgvector extension is not installed (run the migrations)"
        raise DependencyUnavailableError(msg)
    if parse_version(str(version)) < MIN_PGVECTOR_VERSION:
        msg = f"pgvector {version} is too old; >= 0.8 is required"
        raise DependencyUnavailableError(msg)
    return str(version)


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
