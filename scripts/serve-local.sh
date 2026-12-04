#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
test -f frontend/dist/index.html || (cd frontend && npm run build)
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
exec "${MVE_PYTHON:-.venv/bin/python}" -m uvicorn backend.app.main:app \
  --host "${MVE_HOST:-127.0.0.1}" --port "${PORT:-8080}" --workers 1 --no-access-log
