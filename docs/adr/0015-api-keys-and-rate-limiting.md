# ADR-0015: API keys and fixed-window rate limiting with an in-process fallback

- **Status:** Accepted (amended in Phase 6: `bypass_cache` requires an admin key)
- **Date:** 2026-12-20
- **Related:** [ADR-0006](0006-generational-semantic-cache.md), [ADR-0008](0008-observability-and-evaluation.md), [architecture.md §8](../architecture.md#8-redis)

## Context

Every accepted `/v1/query` can end in a paid LLM call. Phase 5 is the first phase that puts the
API in front of anyone else. That needs two things:

- a way to know who is calling;
- a bound on how often a caller can reach the LLM.

The bound is a **cost control** as much as an abuse control. Redis already holds the cache and is
the natural counter store, but Redis is an accelerator in this design, never a hard dependency
(ADR-0006). So the rate limiter must decide what happens when Redis is down.

## Decision

**API keys.**

- `X-API-Key` is checked against `API_KEYS`. `GET /v1/metrics` instead requires a key from
  `ADMIN_API_KEYS`; client keys are rejected there.
- Both settings are comma-separated lists, read from the environment.
- The presented key is compared with **every** configured key using `hmac.compare_digest`,
  without stopping at the first match. The response time does not reveal which key matched, or
  how much of one.
- Only `key_id` (the first 12 hex characters of the key's SHA-256) reaches Redis and the logs.
  The key itself never does.
- `/health` and `/ready` take neither credentials nor quota: load balancers and orchestrators
  must be able to probe without a secret.

**Environments.**

- `ENVIRONMENT` is `dev | test | staging | prod`. The short `prod` is canonical; `production`
  is a validation error.
- In `dev` and `test`, empty key lists mean authentication is **off**, and a warning is logged
  at startup.
- In `staging` and `prod`, the API **refuses to start** without both lists.
- Staging also hides the debug `/v1/search` route, like production. Staging should fail the
  same way production would.

**Rate limit.**

- The limit is a fixed window: `RATE_LIMIT_REQUESTS` per `RATE_LIMIT_WINDOW_SECONDS`, with
  defaults of 60 requests per 60 seconds.
- The client is the API key id. With authentication off, it is the remote address.
- Each request runs `INCR rl:{client}:{window}` and `EXPIRE … window+1 NX` in one `MULTI/EXEC`.
  Every counter therefore has a TTL, which the `volatile-lru` eviction policy relies on.
- Over the limit, the API returns `429 rate_limited` with `Retry-After`, the number of seconds
  until the window ends. Every response carries `X-RateLimit-Limit` and `X-RateLimit-Remaining`.

**Redis down: degraded mode, not fail-open.**

- On a Redis error, the shared circuit breaker opens for `REDIS_RETRY_AFTER_SECONDS`. That gives
  one log line per outage and no connection timeout on every request.
- While the circuit is open, an **in-process** fixed window enforces the same limit.
  Responses carry `X-RateLimit-Mode: degraded`.
- The in-process table is capped at 10,000 client windows; older windows are pruned.

### Addendum (2026-12-21): skipping the answer cache needs an admin key

- **Finding.** `bypass_cache` on `POST /v1/query` was a plain request field: any client key
  could make every request skip L1 and L2 and reach the LLM. With a paid model that is a cost
  lever, and with a local one it is an easy way to saturate the single Ollama slot. Found
  while planning the Phase 6 load test, which needs cache-off requests.
- **Decision.**
  - `bypass_cache: true` is accepted only with an **admin key** in `X-API-Key`. With a client
    key the request is refused with `403 forbidden` ("bypass_cache requires an admin key"),
    before retrieval or the LLM runs. `bypass_cache: false` needs no admin key.
  - **An admin key is also a valid client key** on the client routes, so an operator can send
    the cache-off request with one key. The rate limit counts it under its own key id like
    any client. Client keys stay rejected on `/v1/metrics`.
  - With admin authentication off (`dev`/`test` without `ADMIN_API_KEYS`), bypass is allowed,
    as `/v1/metrics` is. `staging` and `prod` cannot start without admin keys, so there it is
    always enforced.
- **Alternatives.** Silently ignoring the flag for clients (the caller would not know its
  request was cached); a separate `X-Admin-Key` header (two secrets per request for one
  operator); dropping the flag (the eval runner and the load test need cache-off requests).
- **Verification (unit).** Client key + bypass → 403 and the orchestrator is not called;
  admin key + bypass → 200 with `BYPASS`; client key without bypass → 200; admin key on a client
  route → 200; client key on `/v1/metrics` → 401; auth off + bypass → 200.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Fail open when Redis is down | A Redis outage would remove the only bound on LLM spend, exactly when the system is already degraded. Rate limiting exists for cost control, so it must not disappear with its store. |
| Fail closed (reject every request) | Turns a cache outage into a full outage; Redis is not a correctness dependency (ADR-0006). |
| Sliding window or token bucket in Redis (Lua) | Smoother at window edges, but a Lua script is more to review. A fixed window allows up to 2× the limit across a window boundary, which is acceptable for a per-minute cost guard. |
| Rate limiting only at a reverse proxy | Still recommended as the first line, but the proxy does not know API keys, and the app must protect itself when deployed without one. |
| OAuth2 / JWT | No user accounts exist in this scope; static keys from a secret store are enough for service-to-service use and are easy to rotate (list two keys during a rotation). |

## Consequences

**Positive**

- No unauthenticated path to the LLM in staging or production; misconfiguration fails at
  startup, not at the first request.
- LLM spend stays bounded during a Redis outage.
- Probes keep working without secrets.

**Negative / costs**

- In degraded mode each API process counts separately. With N processes the effective limit is
  up to N × `RATE_LIMIT_REQUESTS`: looser, but still bounded. Counters reset when a process
  restarts.
- One Redis round trip (`MULTI/EXEC`) per request; measured below the cache lookup itself.
- Keys in environment variables must be rotated by redeploying; a secret manager is the
  production answer.

## Verification

- **Unit:**
  - key verification (constant-time loop, parsing);
  - the in-process window (limits, windows, per client);
  - the degraded fallback with a failing Redis;
  - the circuit breaker;
  - startup errors per environment;
  - `production` rejected as an environment name.
- **Integration (Redis 8):**
  - 429 + `Retry-After` on the fourth request with a limit of 3, and probes not limited;
  - 401 without a key or with a wrong one;
  - an admin key required for `/v1/metrics`;
  - with Redis unreachable: queries still answer, the response is marked `degraded`, and the
    third request with a limit of 2 is rejected;
  - `staging` and `prod` refuse to start without keys.

## Revisit when

There are end users with identities (per-user quotas, OAuth2). Or the deployment runs many API
processes, so that the N× degraded limit matters; then use a shared fallback such as Postgres
advisory counters, or a proxy-level limit.
