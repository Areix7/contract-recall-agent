#!/usr/bin/env bash
set -euo pipefail

cd /mnt/d/Agent/contract-recall-agent
mkdir -p data/logs /mnt/d/Agent/.tmp /mnt/d/Agent/.cache /mnt/d/Agent/.pycache

if [ -f data/logs/web.pid ]; then
  old_pid="$(cat data/logs/web.pid 2>/dev/null || true)"
  if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
    kill "$old_pid" || true
  fi
fi
pkill -f '/mnt/d/qwen2.5-1.5b-instruct/.venv/bin/python -m app.web' 2>/dev/null || true
sleep 1

export TMPDIR=/mnt/d/Agent/.tmp
export XDG_CACHE_HOME=/mnt/d/Agent/.cache
export HF_HOME=/mnt/d/Agent/.cache/huggingface
export PYTHONPYCACHEPREFIX=/mnt/d/Agent/.pycache
export LINKCRUX_DATA_DIR=/mnt/d/Agent/contract-recall-agent/data
export LINKCRUX_DB_PATH=/mnt/d/Agent/contract-recall-agent/data/contracts.sqlite3
export LINKCRUX_RECALL_AGENT_MODEL_ID=Qwen/Qwen3-VL-4B-Instruct
export LINKCRUX_RECALL_AGENT_MODEL_PATH=/mnt/d/models/Qwen3-VL-4B-Instruct
export LINKCRUX_RECALL_AGENT_LOAD_4BIT=1
export LINKCRUX_RECALL_AGENT_USE_MODEL=1
export LINKCRUX_ENABLE_SAG2=1
export LINKCRUX_APP_HOST=127.0.0.1
export LINKCRUX_APP_PORT=8775

nohup /mnt/d/qwen2.5-1.5b-instruct/.venv/bin/python -m app.web > data/logs/web.log 2>&1 &
echo $! > data/logs/web.pid

for _ in $(seq 1 30); do
  if curl -fsS --max-time 2 http://127.0.0.1:8775/api/health >/dev/null 2>&1; then
    cat data/logs/web.pid
    curl -fsS --max-time 2 http://127.0.0.1:8775/api/health
    echo
    exit 0
  fi
  sleep 1
done

echo "service failed to start" >&2
tail -n 80 data/logs/web.log >&2
exit 1
