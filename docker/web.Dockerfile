# syntax=docker/dockerfile:1.7
# Web frontend (ADR-0017): static files and an allowlisting proxy to the API. No database driver,
# no model and no provider code.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM ${PYTHON_IMAGE}

COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /bin/
# Top-level versions as in uv.lock.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --compile-bytecode \
        "starlette==1.11.2" "uvicorn==0.58.0" "httpx==0.29.0" \
        "pydantic-settings==2.16.4" "pydantic==2.14.4"

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app
WORKDIR /app
COPY --chown=app:app src/documind/__init__.py ./src/documind/__init__.py
COPY --chown=app:app src/documind/web ./src/documind/web

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UI_RESULTS_DIR=/app/results

USER app
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2).status == 200 else 1)"]
CMD ["uvicorn", "documind.web.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
