#!/usr/bin/env bash
# Локальный запуск llama-server (Qwen3-4B GGUF), FastAPI и Streamlit одной командой.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python3}"
API_PORT="${API_PORT:-8000}"
UI_PORT="${UI_PORT:-8501}"
LLM_PORT="${LLM_PORT:-8080}"
LLM_BACKEND="${LLM_BACKEND:-llama_server}"
LLM_MODEL="${LLM_MODEL:-Qwen/Qwen3-4B-GGUF:Q4_K_M}"

PIDS=()

cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

if [ "$LLM_BACKEND" = "llama_server" ]; then
  if ! command -v llama-server >/dev/null 2>&1; then
    echo "llama-server не найден. Установите llama.cpp: brew install llama.cpp" >&2
    echo "или запустите через Docker: docker compose up --build" >&2
    exit 1
  fi
  echo "Запускаю llama-server с $LLM_MODEL (первый запуск скачает GGUF)..."
  llama-server -hf "$LLM_MODEL" --host 127.0.0.1 --port "$LLM_PORT" \
    --ctx-size 4096 --parallel 1 --cache-ram 0 &
  LLM_PID=$!
  PIDS+=("$LLM_PID")
  echo "Жду готовности llama-server на порту $LLM_PORT..."
  for _ in $(seq 1 600); do
    if curl -fsS "http://127.0.0.1:${LLM_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    if ! kill -0 "$LLM_PID" 2>/dev/null; then
      echo "llama-server завершился с ошибкой" >&2
      wait "$LLM_PID" || true
      exit 1
    fi
    sleep 1
  done
fi

LLM_SERVER_URL="http://127.0.0.1:${LLM_PORT}" \
LLM_BACKEND="$LLM_BACKEND" \
LLM_MODEL="$LLM_MODEL" \
  "$PYTHON" -m uvicorn app.api:app --host 127.0.0.1 --port "$API_PORT" &
API_PID=$!
PIDS+=("$API_PID")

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
