"""Create the database named in ``DATABASE_URL`` if it does not exist yet.

    python -m documind.db.bootstrap && alembic upgrade head

Used by the compose ``migrate-ml`` service: the ``ml`` profile keeps its chunks (real bge-m3
vectors) in their own database, so they can never mix with the fake-embedding chunks of the
default stack in one index.
"""

from __future__ import annotations

import asyncio
import re

from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import create_async_engine

from documind.core.config import get_settings

_SAFE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


async def ensure_database(url: str) -> bool:
    """Return True if the database was created."""
    target = make_url(url)
    name = target.database or ""
    if not _SAFE_NAME.match(name):
        msg = f"refusing to create database with unsafe name {name!r}"
        raise ValueError(msg)
    engine = create_async_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}
            )
            if exists:
                return False
            await conn.execute(text(f'CREATE DATABASE "{name}"'))
            return True
    finally:
        await engine.dispose()


def main() -> None:
    created = asyncio.run(ensure_database(get_settings().database_url.get_secret_value()))
    print("database created" if created else "database exists")


if __name__ == "__main__":
    main()
