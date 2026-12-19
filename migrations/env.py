"""Alembic environment (async, asyncpg).

URL resolution order:
1. ``config.attributes["url"]``: tests inject the testcontainers URL this way.
2. ``DATABASE_URL`` from documind settings.

Migrations are hand-written (see versions/). ``target_metadata`` is set so that tooling such as
the drift test can compare the ORM with the migrated schema.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from documind.core.config import get_settings
from documind.models import Base

config = context.config

# The CLI configures logging from alembic.ini. Programmatic callers (tests) leave theirs alone.
if config.config_file_name is not None and config.attributes.get("configure_logging", True):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _database_url() -> str:
    injected = config.attributes.get("url")
    if injected:
        return str(injected)
    return get_settings().database_url.get_secret_value()


def run_migrations_offline() -> None:
    """Render SQL without a database: ``alembic upgrade head --sql``."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _run_sync(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    engine = create_async_engine(_database_url(), poolclass=pool.NullPool)
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_run_sync)
    finally:
        await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
