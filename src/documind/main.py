"""Application factory and lifespan.

Run with: ``uvicorn documind.main:create_app --factory``
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio.to_thread
from fastapi import FastAPI

from documind import __version__
from documind.api.container import build_container
from documind.api.errors import register_exception_handlers
from documind.api.middleware import RequestContextMiddleware
from documind.api.routers import collections, documents, health, metrics, query, search
from documind.api.security import ADMIN, CLIENT
from documind.core.config import RerankerProviderName, Settings, get_settings
from documind.core.logging import configure_logging, get_logger
from documind.db.migrations import read_head_revision
from documind.db.session import create_engine, create_redis, create_session_factory
from documind.observability.cost import PriceTable
from documind.providers.factory import build_providers
from documind.services.cache.scope import answer_fingerprint, fingerprint_parts
from documind.services.generation.prompt_builder import PromptBuilder
from documind.services.guardrails.evidence_gate import calibration_warning

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    errors = settings.api_startup_errors()
    if errors:
        raise RuntimeError("invalid API configuration: " + "; ".join(errors))
    if not settings.api_key_set:
        logger.warning(
            "authentication_disabled",
            environment=settings.environment.value,
            detail="API_KEYS is empty: /v1 routes accept requests without X-API-Key",
        )
    if not settings.admin_api_key_set:
        logger.warning("admin_authentication_disabled", detail="ADMIN_API_KEYS is empty")
    prices = PriceTable.load(settings.llm_prices_path)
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
    session_factory = create_session_factory(engine)
    redis = create_redis(settings)
    container = build_container(
        settings,
        engine=engine,
        session_factory=session_factory,
        redis=redis,
        providers=providers,
        expected_schema_revision=expected_revision,
        prices=prices,
    )
    app.state.container = container
    writer = container.query_log_writer
    semantic = container.semantic_cache
    writer.start()
    # Best effort: with Redis down the index is created on first use instead.
    semantic_ready = await semantic.ensure_index()
    logger.info(
        "startup",
        environment=settings.environment.value,
        version=__version__,
        schema_revision=expected_revision,
        llm_provider=settings.llm_provider.value,
        llm_model=settings.resolved_llm_model,
        evidence_threshold=settings.evidence_threshold,
        answer_fingerprint=answer_fingerprint(settings),
        fingerprint_parts=fingerprint_parts(settings),
        semantic_cache_ready=semantic_ready,
        cache_similarity_threshold=settings.cache_similarity_threshold,
        query_log_mode=settings.query_log_mode,
    )
    try:
        yield
    finally:
        await writer.stop()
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
    app.include_router(collections.router, dependencies=CLIENT)
    app.include_router(documents.router, dependencies=CLIENT)
    app.include_router(query.router, dependencies=CLIENT)
    app.include_router(metrics.router, dependencies=ADMIN)
    if not settings.environment.production_like:
        # Debug endpoint: raw chunks and internal scores are not for end users.
        app.include_router(search.router, dependencies=CLIENT)
    return app
