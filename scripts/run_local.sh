#!/usr/bin/env bash
# Локальный запуск API и Streamlit одной командой (без Docker).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python3}"
API_PORT="${API_PORT:-8000}"
UI_PORT="${UI_PORT:-8501}"

"$PYTHON" -m uvicorn app.api:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!

cleanup() {
  kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 240); do
  if curl -fsS "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "API завершился с ошибкой при запуске" >&2
    wait "$API_PID" || true
    exit 1
  fi
  sleep 1
done

API_URL="http://127.0.0.1:${API_PORT}" "$PYTHON" -m streamlit run app/ui.py \
  --server.port "$UI_PORT"
