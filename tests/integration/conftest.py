"""Integration fixtures: real Postgres (pgvector) and Redis via testcontainers.

Every test in this directory gets the ``integration`` marker. If Docker is not reachable, the
tests are skipped rather than failed, so ``pytest -m "not integration"`` and laptops without
Docker keep working. CI always has Docker, so they always run there.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from documind.db.migrations import read_head_revision

REPO_ROOT = Path(__file__).resolve().parents[2]
POSTGRES_IMAGE = "pgvector/pgvector:pg17"
REDIS_IMAGE = "redis:8"
EMBEDDING_DIM = 1024
# The newest shipped migration, so tests do not need editing for every new revision.
HEAD_REVISION = read_head_revision(REPO_ROOT / "alembic.ini")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if Path(str(item.fspath)).is_relative_to(Path(__file__).parent):
            item.add_marker(pytest.mark.integration)


def _docker_available() -> bool:
    try:
        import docker

        client = docker.from_env()
        client.ping()
    except Exception:
        return False
    return True


@pytest.fixture(scope="session")
def docker_ok() -> None:
    if not _docker_available():
        pytest.skip("Docker is not available; integration tests need testcontainers")


@dataclass(frozen=True)
class PostgresInfo:
    host: str
    port: int
    user: str
    password: str
    dbname: str

    def url(self, dbname: str | None = None) -> str:
        db = dbname or self.dbname
        return f"postgresql+asyncpg://{self.user}:{self.password}@{self.host}:{self.port}/{db}"


@pytest.fixture(scope="session")
def postgres(docker_ok: None) -> Iterator[PostgresInfo]:
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(
        POSTGRES_IMAGE, username="documind", password="documind", dbname="documind"
    ) as container:
        yield PostgresInfo(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            user="documind",
            password="documind",
            dbname="documind",
        )


@pytest.fixture(scope="session")
def redis_server_url(docker_ok: None) -> Iterator[str]:
    from testcontainers.community.redis import RedisContainer

    with RedisContainer(REDIS_IMAGE) as container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(6379)
        yield f"redis://{host}:{port}/0"


@pytest.fixture
def redis_url(redis_server_url: str) -> str:
    """The session's Redis, emptied before each test. The rate limiter counts per client and
    fixed window (every test client is 127.0.0.1): without this, counts from earlier test files
    add up and a later test gets 429 depending on where the window boundary falls."""
    import redis

    client = redis.Redis.from_url(redis_server_url)
    try:
        client.flushdb()
    finally:
        client.close()
    return redis_server_url


async def _create_database(admin_url: str, name: str) -> None:
    engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{name}"'))
    finally:
        await engine.dispose()


def alembic_config(url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.attributes["url"] = url
    cfg.attributes["embedding_dim"] = EMBEDDING_DIM
    cfg.attributes["configure_logging"] = False
    return cfg


@pytest.fixture
def fresh_database_url(postgres: PostgresInfo) -> str:
    """An empty database, unique to one test (used by the migration round-trip test)."""
    name = f"test_{uuid.uuid4().hex[:12]}"
    asyncio.run(_create_database(postgres.url(), name))
    return postgres.url(name)


@pytest.fixture(scope="session")
def migrated_database_url(postgres: PostgresInfo) -> str:
    """A database migrated to head once per session, shared by schema tests."""
    name = f"migrated_{uuid.uuid4().hex[:12]}"
    asyncio.run(_create_database(postgres.url(), name))
    url = postgres.url(name)
    command.upgrade(alembic_config(url), "head")
    return url


@pytest.fixture(scope="session")
def template_database(postgres: PostgresInfo) -> str:
    """A database migrated to head once, cloned per test with CREATE DATABASE ... TEMPLATE.

    Queue tests need a database of their own: a claim takes *any* due job, so a shared
    database would let tests steal each other's jobs.
    """
    name = f"template_{uuid.uuid4().hex[:12]}"
    asyncio.run(_create_database(postgres.url(), name))
    command.upgrade(alembic_config(postgres.url(name)), "head")
    return name


async def _clone_database(admin_url: str, template: str, name: str) -> None:
    engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            await conn.execute(text(f'CREATE DATABASE "{name}" TEMPLATE "{template}"'))
    finally:
        await engine.dispose()


@pytest.fixture
async def isolated_database_url(postgres: PostgresInfo, template_database: str) -> str:
    """A migrated database unique to one test."""
    name = f"test_{uuid.uuid4().hex[:12]}"
    await _clone_database(postgres.url(), template_database, name)
    return postgres.url(name)
