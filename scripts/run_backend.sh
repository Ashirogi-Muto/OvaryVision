#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

HOST="${OVARYVISION_API_HOST:-127.0.0.1}"
PORT="${OVARYVISION_API_PORT:-8100}"
PID_FILE="$ROOT_DIR/logs/backend.pid"
OUT_LOG="$ROOT_DIR/logs/backend_stdout.log"

mkdir -p "$ROOT_DIR/logs"

CMD="${1:-start}"

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE")"
    if kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

case "$CMD" in
  start)
    if is_running; then
      echo "OvaryVision backend already running (PID $(cat "$PID_FILE")) at http://$HOST:$PORT"
      exit 0
    fi
    if [[ ! -x "$ROOT_DIR/.venv/bin/uvicorn" ]]; then
      echo "ERROR: .venv/bin/uvicorn not found. Run venv setup first." >&2
      exit 1
    fi
    setsid "$ROOT_DIR/.venv/bin/uvicorn" ovaryvision.serving.app:app \
      --host "$HOST" \
      --port "$PORT" \
      --workers 1 \
      --log-level info \
      </dev/null >"$OUT_LOG" 2>&1 &
    PID=$!
    echo "$PID" >"$PID_FILE"
    for _ in $(seq 1 20); do
      if curl -sf "http://$HOST:$PORT/api/health" >/dev/null 2>&1; then
        echo "Started OvaryVision backend (PID $PID) and verified /api/health at http://$HOST:$PORT"
        exit 0
      fi
      if ! kill -0 "$PID" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "$PID" 2>/dev/null; then
      echo "Started OvaryVision backend (PID $PID) at http://$HOST:$PORT (still warming up)"
    else
      echo "ERROR: Backend failed to stay running. Tail of $OUT_LOG:" >&2
      tail -n 30 "$OUT_LOG" >&2
      exit 1
    fi
    ;;
  stop)
    if is_running; then
      PID="$(cat "$PID_FILE")"
      kill "$PID"
      sleep 1
      if kill -0 "$PID" 2>/dev/null; then
        kill -9 "$PID" || true
      fi
      rm -f "$PID_FILE"
      echo "Stopped OvaryVision backend (PID $PID)."
    else
      rm -f "$PID_FILE"
      echo "Backend is not running."
    fi
    ;;
  status)
    if is_running; then
      echo "RUNNING (PID $(cat "$PID_FILE")) on http://$HOST:$PORT"
    else
      echo "STOPPED"
      exit 1
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|status}" >&2
    exit 2
    ;;
esac
