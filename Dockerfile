# syntax=docker/dockerfile:1
FROM node:22-bookworm-slim AS frontend-build
WORKDIR /build
RUN --mount=type=bind,source=frontend,target=/source \
    cp -R /source/. . \
    && npm ci --cache /tmp/mve-npm --no-audit --no-fund \
    && npm run build \
    && rm -rf node_modules /tmp/mve-npm

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PORT=8080 \
    MVE_DATA_DIR=/data HF_HOME=/data/hub HF_HUB_DISABLE_XET=1 \
    TOKENIZERS_PARALLELISM=false
WORKDIR /app
RUN --mount=type=bind,source=backend,target=/source/backend \
    --mount=type=bind,source=datasets,target=/source/datasets \
    --mount=type=bind,from=frontend-build,source=/build/dist,target=/source/web \
    groupadd --system mve && useradd --system --gid mve --no-create-home mve \
    && mkdir -p /data frontend/dist && chown mve:mve /data \
    && cp -R /source/backend /source/datasets . && cp -R /source/web/. frontend/dist/ \
    && chmod -R a+rX backend datasets frontend \
    && pip install --no-cache-dir --no-compile --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu \
    && pip install --no-cache-dir --no-compile -r backend/requirements.txt
USER mve
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=35s \
  CMD python -c 'import os, urllib.request; urllib.request.urlopen("http://127.0.0.1:" + os.environ["PORT"] + "/health", timeout=2).close()'
CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port \"${PORT:-8080}\" --workers 1 --no-access-log"]
