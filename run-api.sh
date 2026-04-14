#!/usr/bin/env bash
# Fast startup (recommended for demos): one process, no file watcher.
# Why the old script felt slow: --reload spawns a supervisor + scans directories; your
# repo also has casechecker-ui/.next/ (thousands of files) under the same folder tree.
# For auto-reload while editing Python, use: ./run-api-dev.sh
cd "$(dirname "$0")"
exec uvicorn main:app --host 0.0.0.0 --port 8000 --log-level info
