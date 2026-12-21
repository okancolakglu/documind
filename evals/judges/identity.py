"""The judge's weights identity: Ollama's model digest (part of the verdict cache key)."""

from __future__ import annotations

import httpx


def ollama_digest(base_url: str, model: str, *, timeout: float = 10.0) -> str:
    """Digest of ``model`` from ``GET /api/tags``. A re-pulled tag with new weights changes the
    digest, so cached verdicts of the old weights are not reused."""
    response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
    response.raise_for_status()
    wanted = model if ":" in model else f"{model}:latest"
    for entry in response.json().get("models", []):
        if entry.get("name") == wanted or entry.get("model") == wanted:
            return str(entry["digest"])
    msg = f"judge model {model!r} is not pulled in Ollama at {base_url}"
    raise LookupError(msg)
