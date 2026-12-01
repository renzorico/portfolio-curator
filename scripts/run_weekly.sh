#!/bin/zsh
# Weekly entry point, run by launchd (see launchd/ and README > Schedule).
# Order: preflight, eval (optional), weekly run. Logs go to logs/<date>.log.
set -euo pipefail

ROOT="${0:A:h:h}"
cd "$ROOT"
mkdir -p logs
LOG="logs/$(date +%F).log"
exec >>"$LOG" 2>&1
echo "== portfolio-curator weekly run $(date -Iseconds)"

PHOENIX_PID=""
cleanup() { [[ -n "$PHOENIX_PID" ]] && kill "$PHOENIX_PID" 2>/dev/null || true; }
trap cleanup EXIT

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
