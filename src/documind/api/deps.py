"""FastAPI dependencies.

Each dependency is a small function, so tests can replace any of them with
``app.dependency_overrides[dep] = stub``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from documind.api.container import AppContainer
from documind.core.config import Settings
from documind.core.errors import DependencyUnavailableError
from documind.providers.factory import Providers
from documind.services.readiness import ReadinessService, default_checks


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_container(request: Request) -> AppContainer:
    container = getattr(request.app.state, "container", None)
    if not isinstance(container, AppContainer):
        msg = "application resources are not initialised (lifespan has not run)"
        raise DependencyUnavailableError(msg)
    return container


ContainerDep = Annotated[AppContainer, Depends(get_container)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


async def get_session(container: ContainerDep) -> AsyncIterator[AsyncSession]:
    async with container.session_factory() as session:
        yield session


def get_providers(container: ContainerDep) -> Providers:
    return container.providers


def get_readiness_service(container: ContainerDep, settings: SettingsDep) -> ReadinessService:
    return ReadinessService(
        default_checks(
            container.session_factory, container.redis, container.expected_schema_revision
        ),
        timeout_seconds=settings.readiness_timeout_seconds,
    )


SessionDep = Annotated[AsyncSession, Depends(get_session)]
ProvidersDep = Annotated[Providers, Depends(get_providers)]
ReadinessServiceDep = Annotated[ReadinessService, Depends(get_readiness_service)]
