# syntax=docker/dockerfile:1.7
# Streamlit UI. It talks to the API over HTTP only, so the image holds no database driver, no
# model and no provider code: just Streamlit, httpx, pydantic-settings and documind.ui.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM ${PYTHON_IMAGE}

COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /bin/
# Top-level versions as in uv.lock (streamlit is the "ui" extra).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --compile-bytecode \
        "streamlit==1.68.0" "httpx==0.29.0" "pydantic-settings==2.16.4" "pydantic==2.14.4"

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app
WORKDIR /app
COPY --chown=app:app src/documind/__init__.py ./src/documind/__init__.py
COPY --chown=app:app src/documind/ui ./src/documind/ui

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_CLIENT_TOOLBAR_MODE=viewer \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    UI_RESULTS_DIR=/app/results

USER app
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2).status == 200 else 1)"]
CMD ["streamlit", "run", "/app/src/documind/ui/app.py"]
