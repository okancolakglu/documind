"""Authentication and rate limiting as router dependencies (ADR-0015).

* ``/v1/*`` routes need a valid ``X-API-Key`` (when API_KEYS is set) and pass the fixed-window
  rate limit; ``/v1/metrics`` needs an admin key instead. An admin key is also a valid client
  key (ADR-0015 addendum).
* ``bypass_cache: true`` on ``POST /v1/query`` needs an admin key: skipping the cache sends every
  request to the LLM (cost, and the single local model slot).
* ``/health`` and ``/ready`` have neither dependency: probes must work without credentials and
  must not consume a client's quota.
* With authentication off (dev/test without keys) the rate-limit client is the remote address.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import APIKeyHeader

from documind.api.deps import ContainerDep
from documind.core.logging import get_logger
from documind.schemas.query import QueryRequest
from documind.services.security.api_keys import ApiKeyVerifier

logger = get_logger(__name__)

API_KEY_HEADER = "X-API-Key"
_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)
ApiKeyHeaderDep = Annotated[str | None, Depends(_api_key_header)]


def _authenticate(
    verifier: ApiKeyVerifier,
    presented: str | None,
    request: Request,
    also: ApiKeyVerifier | None = None,
) -> str:
    """The client id for rate limiting; raises 401 for a missing or wrong key. ``also`` is a
    second set of keys accepted on the same route (admin keys on client routes)."""
    if not verifier.enabled:
        host = request.client.host if request.client else "unknown"
        return f"ip:{host}"
    key = verifier.verify(presented)
    if key is None and also is not None:
        key = also.verify(presented)
    if key is None:
        raise HTTPException(
            status_code=401,
            detail=f"missing or invalid {API_KEY_HEADER}",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )
    return f"key:{key}"


async def _rate_limit(container: ContainerDep, client: str, response: Response) -> None:
    decision = await container.rate_limiter.hit(client)
    headers = {
        "X-RateLimit-Limit": str(decision.limit),
        "X-RateLimit-Remaining": str(decision.remaining),
    }
    if decision.degraded:
        headers["X-RateLimit-Mode"] = "degraded"
    if not decision.allowed:
        logger.info("rate_limited", client=client, degraded=decision.degraded)
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={**headers, "Retry-After": str(decision.retry_after_seconds)},
        )
    response.headers.update(headers)


async def require_client(
    container: ContainerDep, request: Request, response: Response, api_key: ApiKeyHeaderDep
) -> str:
    client = _authenticate(container.api_keys, api_key, request, also=container.admin_keys)
    await _rate_limit(container, client, response)
    return client


def require_cache_bypass_permission(
    body: QueryRequest, container: ContainerDep, api_key: ApiKeyHeaderDep
) -> None:
    """403 when a query asks to skip the cache without an admin key. Admin auth off (dev/test
    without ADMIN_API_KEYS) allows it, like ``/v1/metrics``."""
    if not body.bypass_cache or not container.admin_keys.enabled:
        return
    if container.admin_keys.verify(api_key) is None:
        raise HTTPException(status_code=403, detail="bypass_cache requires an admin key")


async def require_admin(
    container: ContainerDep, request: Request, response: Response, api_key: ApiKeyHeaderDep
) -> str:
    client = _authenticate(container.admin_keys, api_key, request)
    await _rate_limit(container, client, response)
    return client


CLIENT = [Depends(require_client)]
ADMIN = [Depends(require_admin)]
