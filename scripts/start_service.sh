#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

PID_FILE="$PROJECT_DIR/data/logs/web.pid"
LOG_FILE="$PROJECT_DIR/data/logs/web.log"
mkdir -p "$PROJECT_DIR/data/logs" "$PROJECT_DIR/.tmp" "$PROJECT_DIR/.cache" "$PROJECT_DIR/.pycache"

if [[ -f "$PID_FILE" ]]; then
  old_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
    kill "$old_pid" || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$old_pid" 2>/dev/null; then
        break
      fi
      sleep 0.25
    done
  fi
fi

if [[ -z "${LINKCRUX_APP_PORT:-}" && -f "$PROJECT_DIR/.env" ]]; then
  env_port="$(sed -n 's/^[[:space:]]*LINKCRUX_APP_PORT[[:space:]]*=[[:space:]]*//p' "$PROJECT_DIR/.env" | tail -n 1 | tr -d '\r')"
  env_port="${env_port%\"}"
  env_port="${env_port#\"}"
  if [[ -n "$env_port" ]]; then
    LINKCRUX_APP_PORT="$env_port"
  fi
fi
APP_PORT="${LINKCRUX_APP_PORT:-8775}"

export TMPDIR="${TMPDIR:-$PROJECT_DIR/.tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_DIR/.cache}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$PROJECT_DIR/.pycache}"

nohup "$PROJECT_DIR/run.sh" > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

for _ in $(seq 1 30); do
  if curl -fsS --max-time 2 "http://127.0.0.1:${APP_PORT}/api/health" >/dev/null 2>&1; then
    cat "$PID_FILE"
    curl -fsS --max-time 2 "http://127.0.0.1:${APP_PORT}/api/health"
    echo
    exit 0
  fi
  sleep 1
done

echo "service failed to start" >&2
tail -n 80 "$LOG_FILE" >&2
exit 1
