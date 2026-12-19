"""Application factory and lifespan.

Run with: ``uvicorn documind.main:create_app --factory``
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from documind import __version__
from documind.api.container import AppContainer
from documind.api.errors import register_exception_handlers
from documind.api.middleware import RequestContextMiddleware
from documind.api.routers import health
from documind.core.config import Settings, get_settings
from documind.core.logging import configure_logging, get_logger
from documind.db.session import create_engine, create_redis, create_session_factory
from documind.providers.factory import build_providers

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    engine = create_engine(settings)
    redis = create_redis(settings)
    app.state.container = AppContainer(
        settings=settings,
        engine=engine,
        session_factory=create_session_factory(engine),
        redis=redis,
        providers=build_providers(settings),
    )
    logger.info("startup", environment=settings.environment.value, version=__version__)
    try:
        yield
    finally:
        await redis.aclose()
        await engine.dispose()
        logger.info("shutdown")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)

    app = FastAPI(title="DocuMind", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    register_exception_handlers(app)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health.router)
    return app
