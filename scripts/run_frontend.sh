#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FRONTEND_DIR="$ROOT_DIR/frontend"
PID_FILE="$ROOT_DIR/logs/frontend.pid"
OUT_LOG="$ROOT_DIR/logs/frontend_stdout.log"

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
      echo "OvaryVision frontend already running (PID $(cat "$PID_FILE")) at http://0.0.0.0:5174"
      exit 0
    fi
    npm --prefix "$FRONTEND_DIR" run build
    setsid npm --prefix "$FRONTEND_DIR" run preview </dev/null >"$OUT_LOG" 2>&1 &
    PID=$!
    echo "$PID" >"$PID_FILE"
    for _ in $(seq 1 20); do
      if curl -sf "http://127.0.0.1:5174/" >/dev/null 2>&1; then
        echo "Started OvaryVision frontend preview (PID $PID) at http://0.0.0.0:5174"
        exit 0
      fi
      sleep 0.5
    done
    echo "Started OvaryVision frontend (PID $PID)"
    ;;
  stop)
    if is_running; then
      pid="$(cat "$PID_FILE")"
      kill "$pid" 2>/dev/null || true
      rm -f "$PID_FILE"
      echo "Stopped OvaryVision frontend (PID $pid)"
    else
      rm -f "$PID_FILE"
      echo "OvaryVision frontend is not running"
    fi
    ;;
  status)
    if is_running; then
      echo "RUNNING (PID $(cat "$PID_FILE"))"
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
