#!/bin/sh
# Run the Hive server locally on :8080
cd "$(dirname "$0")"
PYTHONPATH=core:server exec .venv/bin/uvicorn app.main:app --app-dir server --port 8080 --no-access-log "$@"
