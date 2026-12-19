"""Process-wide resources created in the lifespan and shared by all requests."""

from __future__ import annotations

from dataclasses import dataclass

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from documind.core.config import Settings
from documind.providers.factory import Providers


@dataclass(frozen=True, slots=True)
class AppContainer:
    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: Redis
    providers: Providers
    # Alembic head of the migrations shipped with this code, read once at startup (ADR-0009).
    expected_schema_revision: str
