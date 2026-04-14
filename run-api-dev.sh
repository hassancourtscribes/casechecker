#!/usr/bin/env bash
# Development: auto-reload on Python changes (slower startup, extra process).
cd "$(dirname "$0")"
exec uvicorn main:app --host 0.0.0.0 --port 8000 \
  --reload \
  --reload-dir . \
  --reload-exclude "casechecker-ui/**" \
  --reload-exclude "**/.next/**" \
  --reload-exclude "**/node_modules/**" \
  --log-level info
