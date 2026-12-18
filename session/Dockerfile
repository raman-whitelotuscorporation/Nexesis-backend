# syntax=docker/dockerfile:1
# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=0 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 UV_HTTP_TIMEOUT=300

ARG APP_DIR=session
WORKDIR /opt/app

COPY ./${APP_DIR}/pyproject.toml .
COPY ./${APP_DIR}/uv.lock* .
COPY ./sharedlib ../sharedlib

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
ARG APP_DIR=session

WORKDIR /opt/app

RUN useradd -m appuser \
    && mkdir -p /opt/app \
    && chown appuser /opt/app

COPY --from=builder --chown=appuser /opt/app/.venv  .venv
COPY --from=builder --chown=appuser /opt/app/package ./package

COPY --chown=appuser ./${APP_DIR}/package/alembic.ini alembic.ini
COPY --chown=appuser ./${APP_DIR}/config/run.sh     run.sh
COPY --chown=appuser ./${APP_DIR}/config/migrate.sh migrate.sh

RUN find /opt/app -name "*.sh" -exec sed -i 's/\r$//' {} + \
    && chmod +x /opt/app/*.sh

USER appuser
ENV PATH="/opt/app/.venv/bin:$PATH"

HEALTHCHECK --interval=10s --timeout=5s --retries=3 --start-period=20s \
    CMD test -f /tmp/session-migrations-complete && kill -0 1

CMD ["/opt/app/run.sh"]
