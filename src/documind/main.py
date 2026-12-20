"""Application factory and lifespan.

Run with: ``uvicorn documind.main:create_app --factory``
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio.to_thread
from fastapi import FastAPI

from documind import __version__
from documind.api.container import AppContainer
from documind.api.errors import register_exception_handlers
from documind.api.middleware import RequestContextMiddleware
from documind.api.routers import collections, documents, health, query, search
from documind.core.config import Environment, RerankerProviderName, Settings, get_settings
from documind.core.logging import configure_logging, get_logger
from documind.db.migrations import read_head_revision
from documind.db.session import create_engine, create_redis, create_session_factory
from documind.providers.factory import build_providers
from documind.services.generation.prompt_builder import PromptBuilder
from documind.services.guardrails.evidence_gate import calibration_warning

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    # Read before anything is opened: a missing or branched migration set fails startup.
    expected_revision = read_head_revision(settings.alembic_config)
    PromptBuilder(settings.prompt_version)  # an unknown PROMPT_VERSION fails startup
    warning = calibration_warning(
        reranker_identity=settings.reranker_identity,
        calibrated_for=settings.evidence_threshold_calibrated_for,
        uses_real_reranker=settings.reranker_provider is RerankerProviderName.CROSS_ENCODER,
    )
    if warning:
        logger.warning("evidence_threshold_uncalibrated", detail=warning)
    # Building providers may load a model from disk (sentence-transformers): keep it off the
    # event loop.
    providers = await anyio.to_thread.run_sync(build_providers, settings)
    engine = create_engine(settings)
    redis = create_redis(settings)
    app.state.container = AppContainer(
        settings=settings,
        engine=engine,
        session_factory=create_session_factory(engine),
        redis=redis,
        providers=providers,
        expected_schema_revision=expected_revision,
    )
    logger.info(
        "startup",
        environment=settings.environment.value,
        version=__version__,
        schema_revision=expected_revision,
        llm_provider=settings.llm_provider.value,
        llm_model=settings.resolved_llm_model,
        evidence_threshold=settings.evidence_threshold,
    )
    try:
        yield
    finally:
        await providers.aclose()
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
    app.include_router(collections.router)
    app.include_router(documents.router)
    app.include_router(query.router)
    if settings.environment is not Environment.PROD:
        # Debug endpoint: raw chunks and internal scores are not for end users.
        app.include_router(search.router)
    return app
