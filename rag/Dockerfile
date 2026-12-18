# syntax=docker/dockerfile:1
# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=0 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 UV_HTTP_TIMEOUT=300

ARG APP_DIR=rag
WORKDIR /opt/app

COPY ./${APP_DIR}/pyproject.toml .
COPY ./${APP_DIR}/uv.lock* .
COPY ./sharedlib ../sharedlib

# chromadb + hnswlib ship pre-built arm64 wheels — no gcc needed on Apple Silicon
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --no-editable \
    2>/dev/null || uv sync --no-dev --no-editable

COPY ./${APP_DIR}/package /opt/app/package
COPY ./${APP_DIR}/config  /opt/app/config

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable \
    2>/dev/null || uv sync --no-dev --no-editable

# ── Stage 2: prod ─────────────────────────────────────────────────────────────
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS prod
ENV PYTHONUNBUFFERED=1
ARG APP_DIR=rag

WORKDIR /opt/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m appuser \
    && mkdir -p /data/ingest /data/fastembed \
    && chown -R appuser /opt/app /data/ingest /data/fastembed

COPY --from=builder --chown=appuser /opt/app/.venv  .venv
COPY --from=builder --chown=appuser /opt/app/package ./package

COPY --chown=appuser ./${APP_DIR}/config/run.sh run.sh

RUN sed -i 's/\r$//' /opt/app/run.sh \
    && chmod +x /opt/app/run.sh

USER appuser
ENV PATH="/opt/app/.venv/bin:$PATH"

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=180s \
    CMD test -f /tmp/rag-rabbit-ready || exit 1

CMD ["/opt/app/run.sh"]
