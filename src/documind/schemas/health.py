"""DTOs for the liveness and readiness endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class CheckStatus(BaseModel):
    ok: bool
    latency_ms: float
    error: str | None = None
    details: dict[str, str | None] = {}


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, CheckStatus]
