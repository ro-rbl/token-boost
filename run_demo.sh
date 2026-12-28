#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Starting TokenBoost live split-screen demo at http://127.0.0.1:8000 ..."
exec .venv/bin/uvicorn token_boost.web_app:app --host 127.0.0.1 --port 8000
