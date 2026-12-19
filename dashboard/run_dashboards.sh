#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_DIR/cluster/common.sh"

FASTAPI_PORT="${1:-8501}"
STREAMLIT_PORT="${2:-8502}"
DISPLAY_HOST="${MAIN_HOST:-127.0.0.1}"
if [ "${CLUSTER_MODE:-pseudo}" = "pseudo" ]; then
  DISPLAY_HOST="127.0.0.1"
fi

echo "Starting FastAPI dashboard on http://${DISPLAY_HOST}:${FASTAPI_PORT} ..."
"$BIGDATA_ROOT/venv/bin/uvicorn" dashboard.api:app --app-dir "$REPO_DIR" --host 0.0.0.0 --port "$FASTAPI_PORT" &
PID_API=$!

echo "Starting Streamlit dashboard on http://${DISPLAY_HOST}:${STREAMLIT_PORT} ..."
"$BIGDATA_ROOT/venv/bin/streamlit" run "$REPO_DIR/dashboard/streamlit_app.py" \
  --server.address 0.0.0.0 --server.port "$STREAMLIT_PORT" --server.headless true &
PID_ST=$!

trap 'kill "$PID_API" "$PID_ST" 2>/dev/null || true' EXIT
wait
