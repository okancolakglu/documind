# ADR-0017: Web frontend served by an allowlisting proxy

- **Status:** Accepted (amended 2026-12-23: Streamlit retired, static demo export)
- **Date:** 2026-12-23
- **Related:** [ADR-0005](0005-hallucination-defense-and-guardrails.md), [ADR-0008](0008-observability-and-evaluation.md), [ADR-0015](0015-api-keys-and-rate-limiting.md)

## Context

The Streamlit UI worked, but its layout and interaction are limited to what Streamlit offers. The
product's claim (every answer is traced to a passage, or refused) needs a UI that can draw that
link. A browser UI brings three constraints:

- **Keys.** `/v1` is protected by `X-API-Key`, and `/v1/metrics` by an admin key. Anything sent to
  a browser can be read by its user.
- **No CORS.** The API sends no CORS headers, so a page on another origin cannot call it.
- **Untrusted text.** Answers, quotes, passages and file names can carry prompt injection or
  markup.

## Decision

`documind.web` is a small Starlette process that serves static files and forwards a **fixed list**
of API calls. The browser only talks to this process.

- The proxy forwards: list/create collections, list/upload documents, get a document, query,
  search, metrics. There is no generic pass-through, and `DELETE` is not exposed.
- Bodies are rebuilt from known fields. `bypass_cache` is never forwarded, because it needs the
  admin key.
- `UI_API_KEY` goes to the client endpoints and `UI_ADMIN_API_KEY` only to `GET /v1/metrics`. Keys
  come from the environment and are never returned or logged. Without an admin key the call is sent
  without one, and the API decides.
- Every `POST` needs the header `X-DocuMind-UI: 1`. Another site cannot send it without a CORS
  preflight, which this process never approves. The `Host` header is checked against
  `UI_ALLOWED_HOSTS` (DNS rebinding).
- A strict Content-Security-Policy allows scripts from this origin only: no inline script, no CDN.
  The page writes data with `textContent` only.
- The frontend is plain ES modules and CSS, with no build step. Google Fonts is the only outside
  resource; without it the page falls back to system fonts.
- Frozen evaluation numbers come from `docs/results/phase6/full/report.json`, not from the page.
- `?demo` runs the page on fixtures, with a permanent label. An API error never switches to demo
  data.

The process has no user login. Anyone who can reach it uses its keys, so Compose publishes it on
`127.0.0.1` only.

> **Amended 2026-12-23:** the Streamlit UI (`documind.ui`) first stayed beside this one and is now
> removed, with its image, its `ui` extra and the `ui` / `ui-ml` services. `web-ml` serves this
> frontend against the real-model API. The cache-bypass checkbox went with it; the API option
> remains for admin clients.

> **Amended 2026-12-23:** `python -m documind.web.export` writes the demo mode as a static site,
> and `.github/workflows/pages.yml` publishes it to GitHub Pages. The export has no proxy, API or
> key, keeps the sample-data label and always runs the fixtures. The security policy moves to a
> meta tag, which cannot carry `frame-ancestors` or the other headers. A public deployment of the
> real stack is a separate decision: it needs access control first.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Next.js + TypeScript | Adds a second toolchain, lock file and CI path for four screens. The proxy would be the same code in another language, outside mypy and import-linter. |
| Static page calling the API directly | Needs CORS on the API and puts the API key in the browser. |
| Serve the page from the API process | The UI would live inside the layer it must only reach over HTTP. |
| Custom Streamlit theme | Cannot draw the citation threads or the fusion diagram without custom components. |

## Consequences

**Positive**

- No API change, no new Python or Node dependency.
- The security rules are ordinary Python, covered by unit tests.

**Negative / costs**

- One more container.
- JavaScript is not type-checked. Larger growth of the frontend would need a build step.
- All browser users share one API key, hence one rate limit (60 requests per minute).

**Risks and mitigations**

- The gate threshold is not part of an API response. The UI draws `UI_EVIDENCE_THRESHOLD`
  (default 0.40), which must match the API's `EVIDENCE_THRESHOLD`. The verdict always comes from
  the API.

## Verification

- `tests/unit/test_web.py`: forwarded routes, dropped fields, key placement, no key in responses,
  request header and host checks, security headers, no HTML sinks in the scripts.
- import-linter: `documind.web` imports no other DocuMind layer.

## Revisit when

- The UI must be reachable by other people: it then needs user authentication.
- The frontend outgrows plain modules.
