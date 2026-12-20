# syntax=docker/dockerfile:1.7
# Multi-stage build: uv resolves and installs into /app/.venv in the builder; the runtime image
# only receives the virtualenv, the Alembic files and a non-root user.

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# --------------------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

# Set INSTALL_ML=true to include sentence-transformers and CPU-only torch (real bge-m3
# embeddings). The default image uses the fake providers and stays small.
ARG INSTALL_ML=false

WORKDIR /app

# 1) Dependencies only: this layer is cached until uv.lock or pyproject.toml change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    extras=""; if [ "$INSTALL_ML" = "true" ]; then extras="--extra ml"; fi; \
    uv sync --frozen --no-dev --no-install-project $extras

# 2) The project itself, installed as a regular (non-editable) package.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    extras=""; if [ "$INSTALL_ML" = "true" ]; then extras="--extra ml"; fi; \
    uv sync --frozen --no-dev --no-editable $extras

# --------------------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app

WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app alembic.ini ./
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app config ./config

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STORAGE_ROOT=/app/data/storage \
    HF_HOME=/app/.cache/huggingface \
    TIKTOKEN_CACHE_DIR=/app/.cache/tiktoken

# Fetch the tokenizer's BPE file at build time, so containers never need network access to
# count tokens. The empty directories are owned by the app user, and named volumes mounted
# over them inherit that ownership.
RUN mkdir -p /app/data/storage /app/.cache/huggingface /app/.cache/tiktoken \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
    && chown -R app:app /app/data /app/.cache

USER app
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"]

CMD ["uvicorn", "documind.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
