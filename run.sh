#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ -n "${LINKCRUX_PYTHON:-}" ]]; then
  PYTHON_BIN="$LINKCRUX_PYTHON"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  echo "Python 3 was not found. Set LINKCRUX_PYTHON or install python3." >&2
  exit 1
fi

export LINKCRUX_DATA_DIR="${LINKCRUX_DATA_DIR:-$PROJECT_DIR/data}"
export LINKCRUX_DB_PATH="${LINKCRUX_DB_PATH:-$LINKCRUX_DATA_DIR/contracts.sqlite3}"
export LINKCRUX_TENANT_ID="${LINKCRUX_TENANT_ID:-linkcrux-demo}"
export LINKCRUX_APP_HOST="${LINKCRUX_APP_HOST:-127.0.0.1}"
export LINKCRUX_APP_PORT="${LINKCRUX_APP_PORT:-8775}"
export PYTHONUTF8=1

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python runtime not found: $PYTHON_BIN" >&2
  exit 1
fi

mkdir -p data/logs
exec "$PYTHON_BIN" -m app.web
