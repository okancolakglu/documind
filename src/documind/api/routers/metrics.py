"""``GET /v1/metrics``: SLO and cost view over ``query_logs``; admin key only (ADR-0008)."""

from __future__ import annotations

import uuid
from dataclasses import asdict

from fastapi import APIRouter, Query

from documind.api.deps import MetricsServiceDep
from documind.schemas.metrics import MetricsResponse
from documind.services.metrics import Window

router = APIRouter(prefix="/v1/metrics", tags=["metrics"])


@router.get("")
async def metrics(
    service: MetricsServiceDep,
    window: Window = "1h",
    collection_id: uuid.UUID | None = Query(default=None),  # noqa: B008
) -> MetricsResponse:
    report = await service.report(window, collection_id)
    return MetricsResponse.model_validate(asdict(report))
