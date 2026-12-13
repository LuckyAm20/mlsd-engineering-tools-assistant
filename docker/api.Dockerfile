FROM python:3.11-slim-bookworm AS base

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

FROM base AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --group api \
    --python /usr/local/bin/python3.11 --no-install-project --no-cache

FROM base
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1
COPY --from=dependencies /app/.venv /app/.venv
COPY scripts ./scripts
COPY service ./service
COPY data/raw/tools.csv data/raw/documents_manifest.csv data/raw/hw3_documents_manifest.csv ./data/raw/
COPY data/raw/documents ./data/raw/documents
COPY data/raw/hw3_documents ./data/raw/hw3_documents
COPY data/processed/hw3_100_tools.csv ./data/processed/
COPY reports/hw3/config.json ./reports/hw3/config.json
COPY reports/hw3_100/config.json ./reports/hw3_100/config.json

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "10"]
