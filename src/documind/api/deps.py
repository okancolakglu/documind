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
from documind.services.collections import CollectionService
from documind.services.documents import DocumentService
from documind.services.ingestion.upload import UploadService
from documind.services.metrics import MetricsService
from documind.services.query import build_orchestrator
from documind.services.rag_orchestrator import PostgresDocumentCatalog, RAGOrchestrator
from documind.services.readiness import ReadinessService, default_checks
from documind.services.retrieval.backend import PostgresSearchBackend
from documind.services.retrieval.hybrid import HybridRetriever, RetrievalSettings
from documind.services.retrieval.search import SearchService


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


def get_collection_service(container: ContainerDep) -> CollectionService:
    return CollectionService(container.session_factory)


def get_document_service(container: ContainerDep) -> DocumentService:
    return DocumentService(container.session_factory, container.providers.storage)


def get_upload_service(container: ContainerDep, settings: SettingsDep) -> UploadService:
    return UploadService(
        container.session_factory,
        container.providers.storage,
        max_attempts=settings.job_max_attempts,
    )


CollectionServiceDep = Annotated[CollectionService, Depends(get_collection_service)]
DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
UploadServiceDep = Annotated[UploadService, Depends(get_upload_service)]


def get_retriever(container: ContainerDep, settings: SettingsDep) -> HybridRetriever:
    # Cheap per-request wiring: the models inside the providers were loaded once in lifespan.
    return HybridRetriever(
        PostgresSearchBackend(
            container.session_factory,
            ef_search=settings.hnsw_ef_search,
            lexical_match_all=settings.lexical_match == "all",
        ),
        container.providers.embeddings,
        container.providers.reranker,
        RetrievalSettings.from_settings(settings),
    )


RetrieverDep = Annotated[HybridRetriever, Depends(get_retriever)]


def get_search_service(container: ContainerDep, retriever: RetrieverDep) -> SearchService:
    return SearchService(retriever, container.session_factory)


SearchServiceDep = Annotated[SearchService, Depends(get_search_service)]


def get_orchestrator(
    container: ContainerDep, settings: SettingsDep, retriever: RetrieverDep
) -> RAGOrchestrator:
    return build_orchestrator(
        settings,
        retriever=retriever,
        llm=container.providers.llm,
        embeddings=container.providers.embeddings,
        classifier=container.providers.injection_classifier,
        catalog=PostgresDocumentCatalog(container.session_factory),
        cache=container.answer_cache,
        sink=container.query_log_sink,
        cost=container.cost,
    )


OrchestratorDep = Annotated[RAGOrchestrator, Depends(get_orchestrator)]


def get_metrics_service(container: ContainerDep) -> MetricsService:
    return MetricsService(
        container.session_factory,
        lambda: container.query_log_writer.stats,
        threshold=container.settings.cache_similarity_threshold,
    )


MetricsServiceDep = Annotated[MetricsService, Depends(get_metrics_service)]
