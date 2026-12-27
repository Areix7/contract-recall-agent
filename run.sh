#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ -z "${LINKCRUX_PYTHON:-}" && -f "$PROJECT_DIR/.env" ]]; then
  env_python="$(sed -n 's/^[[:space:]]*LINKCRUX_PYTHON[[:space:]]*=[[:space:]]*//p' "$PROJECT_DIR/.env" | tail -n 1 | tr -d '\r')"
  env_python="${env_python%\"}"
  env_python="${env_python#\"}"
  if [[ -n "$env_python" ]]; then
    LINKCRUX_PYTHON="$env_python"
  fi
fi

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
export TMPDIR="${TMPDIR:-$PROJECT_DIR/.tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_DIR/.cache}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$PROJECT_DIR/.pycache}"
export PYTHONUTF8=1

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python runtime not found: $PYTHON_BIN" >&2
  exit 1
fi

mkdir -p "$LINKCRUX_DATA_DIR/logs" "$TMPDIR" "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX"
exec "$PYTHON_BIN" -m app.web
