#!/bin/zsh
# Weekly entry point, run by launchd (see launchd/ and README > Schedule).
# Order: start Ollama and Phoenix if needed, preflight, eval (optional), weekly run,
# then stop whatever it started. Logs go to logs/<date>.log.
set -euo pipefail

ROOT="${0:A:h:h}"
cd "$ROOT"
mkdir -p logs
LOG="logs/$(date +%F).log"
exec >>"$LOG" 2>&1
echo "== portfolio-curator weekly run $(date -Iseconds)"

OLLAMA_PORT="${CURATOR_OLLAMA_PORT:-11434}"  # override only to test this script
OLLAMA_URL="http://127.0.0.1:$OLLAMA_PORT"
OLLAMA_PID=""
PHOENIX_PID=""

# Stop only what this script started; an Ollama or Phoenix you run yourself is left alone.
stop() {
  local pid="$1" name="$2"
  [[ -z "$pid" ]] && return 0
  kill "$pid" 2>/dev/null || return 0
  for _ in {1..20}; do kill -0 "$pid" 2>/dev/null || { echo "stopped $name"; return 0; }; sleep 0.5; done
  kill -9 "$pid" 2>/dev/null || true
  echo "killed $name (did not stop within 10 s)"
}
cleanup() { stop "$PHOENIX_PID" phoenix; stop "$OLLAMA_PID" ollama; }
trap cleanup EXIT

# Start Ollama for this run if it isn't up. OLLAMA_HOST pins it to loopback.
if ! curl -fs -o /dev/null "$OLLAMA_URL/api/tags"; then
  OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT" ollama serve >>"logs/ollama.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in {1..60}; do curl -fs -o /dev/null "$OLLAMA_URL/api/tags" && break; sleep 1; done
  curl -fs -o /dev/null "$OLLAMA_URL/api/tags" || { echo "ollama did not start; see logs/ollama.log"; exit 1; }
  echo "started ollama (pid $OLLAMA_PID)"
fi

# Start a local Phoenix for tracing if one isn't already running.
if [[ "${CURATOR_TRACING:-1}" == "1" ]] && ! curl -fsS -o /dev/null http://127.0.0.1:6006/; then
  "$ROOT/scripts/phoenix.sh" >>"logs/phoenix.log" 2>&1 &
  PHOENIX_PID=$!
  for _ in {1..60}; do curl -fsS -o /dev/null http://127.0.0.1:6006/ && break; sleep 2; done
fi

.venv/bin/curator check

if [[ "${CURATOR_WEEKLY_EVAL:-1}" == "1" ]]; then
  .venv/bin/curator eval || echo "eval failed; continuing with the weekly run"
fi

.venv/bin/curator run
echo "== done $(date -Iseconds)"
