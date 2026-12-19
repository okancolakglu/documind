"""Liveness and readiness probes.

* ``GET /health``: liveness. It touches no dependency, so a database outage never makes the
  orchestrator restart healthy API processes.
* ``GET /ready``: readiness. It checks Postgres, pgvector, the schema revision (ADR-0009) and
  Redis, and returns 503 when one of them fails, so the load balancer stops routing traffic here.
"""

from __future__ import annotations

from fastapi import APIRouter, Response

from documind.api.deps import ReadinessServiceDep
from documind.schemas.health import CheckStatus, HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> HealthResponse:
    return HealthResponse()


@router.get(
    "/ready",
    responses={503: {"model": ReadinessResponse, "description": "A dependency is not ready"}},
)
async def ready(response: Response, service: ReadinessServiceDep) -> ReadinessResponse:
    report = await service.run()
    if not report.ready:
        response.status_code = 503
    return ReadinessResponse(
        status="ready" if report.ready else "not_ready",
        checks={
            c.name: CheckStatus(ok=c.ok, latency_ms=c.latency_ms, error=c.error, details=c.details)
            for c in report.checks
        },
    )
