FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SB_VAULT_ROOT=/app/demo-vault \
    SB_STATE_ROOT=/tmp/sb-state

WORKDIR /app

COPY pyproject.toml LICENSE README.md README.zh-CN.md ./
COPY src ./src
COPY demo-vault ./demo-vault
COPY tests ./tests

RUN pip install --upgrade pip \
    && pip install --no-cache-dir ".[dev]" \
    && useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /tmp/sb-state \
    && chown -R appuser:appuser /app /tmp/sb-state

USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD ["python", "-m", "secondbrain_mcp.adapters.healthcheck"]

CMD ["secondbrain-mcp"]
