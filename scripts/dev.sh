#!/usr/bin/env bash
# Arranque local del API con recarga automática.
# Uso: bash scripts/dev.sh   ->  http://127.0.0.1:8000/docs
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -f models/full_pipeline.pkl ]; then
  python scripts/download_model.py
fi
exec uvicorn app.main:app --reload --host 127.0.0.1 --port "${PORT:-8000}"
