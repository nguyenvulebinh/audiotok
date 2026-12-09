#!/usr/bin/env bash
# Cron target of the audiotok_125 campaign. READ-ONLY for the research agent.
#
#   bash research/wake.sh             # what cron runs every 20 min
#   bash research/wake.sh --dry-run   # show the decision and the agent command
#   bash research/wake.sh --force     # run an agent tick even if nothing is due
#
# 1. exit if state/STOP exists or state/START is missing
# 2. single instance (flock); a holder older than 60 min is killed
# 3. make sure research/scheduler.py is running (it keeps the GPUs busy)
# 4. ask research/status.py --needs-agent whether a tick is worth it
# 5. run one headless cursor-agent tick with a fresh context
#    (research/WAKE_PROMPT.md + the wake reason), 40 min timeout,
#    log in state/agent_logs/<ts>.log
# After the deadline, once REPORT.md exists, it stops the campaign.

set -uo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ICEFALL_ROOT=$(cd "$RECIPE_DIR/../../.." && pwd)
cd "$RECIPE_DIR"
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:${PATH:-}"

dry=0
force=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry=1 ;;
    --force) force=1 ;;
    *) echo "unknown option $arg" >&2; exit 1 ;;
  esac
done

STATE=${AUDIOTOK125_STATE_DIR:-$RECIPE_DIR/research/state}
mkdir -p "$STATE/agent_logs"
log() { echo "$(date '+%F %T') wake: $*"; }

if ! python3 -c "import torch, k2, lhotse" >/dev/null 2>&1; then
  set +u
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate audiotok
  set -u
fi
export PYTHONPATH="${ICEFALL_ROOT}:${RECIPE_DIR}/audiotok"
AGENT_MODEL=""
# shellcheck disable=SC1091
source research/config.sh

if [ -f "$STATE/STOP" ]; then log "STOP present, nothing to do"; exit 0; fi
if [ ! -f "$STATE/START" ]; then log "campaign not started (no $STATE/START)"; exit 0; fi

exec 9>"$STATE/wake.lock"
if ! flock -n 9; then
  holder=$(cat "$STATE/wake.pid" 2>/dev/null || true)
  if [ -n "$holder" ] && [ -f "$STATE/wake.pid" ] && \
     [ $(( $(date +%s) - $(stat -c %Y "$STATE/wake.pid") )) -gt 3600 ]; then
    log "stale wake (pid $holder > 60 min): killing it"
    if [ $dry -eq 0 ]; then kill -TERM -- "-$holder" 2>/dev/null || kill -TERM "$holder" 2>/dev/null; fi
  else
    log "previous wake still running (pid ${holder:-?})"
  fi
  exit 0
fi
echo $$ > "$STATE/wake.pid"

sched_pid=$(cat "$STATE/scheduler.pid" 2>/dev/null || true)
if [ -z "$sched_pid" ] || ! kill -0 "$sched_pid" 2>/dev/null; then
  if [ $dry -eq 1 ]; then
    log "would start research/scheduler.py"
  else
    setsid nohup python3 research/scheduler.py >> "$STATE/scheduler.out" 2>&1 < /dev/null 9>&- &
    log "started scheduler (pid $!)"
    sleep 2
  fi
fi

reason=$(python3 research/status.py --needs-agent)
need=$?
phase=$(python3 -c "import sys; sys.path.insert(0, 'research'); import campaign; print(campaign.current_phase())")
if [ $need -ne 0 ] && [ $force -eq 0 ]; then
  log "skip ($phase): $reason"
  if [ "$phase" = "DONE" ] && [ -f research/REPORT.md ] && [ $dry -eq 0 ]; then
    log "deadline passed and REPORT.md exists: stopping the campaign"
    bash research/stop_campaign.sh
  fi
  exit 0
fi

prompt="$(cat research/WAKE_PROMPT.md)

Wake reason: ${reason} (phase ${phase}, $(date '+%F %T'))."
cmd=(cursor-agent -p --force --trust --sandbox disabled --workspace "$ICEFALL_ROOT" --output-format text)
if [ -n "$AGENT_MODEL" ]; then cmd+=(--model "$AGENT_MODEL"); fi

if [ $dry -eq 1 ]; then
  log "would run an agent tick ($phase): $reason"
  echo "command: timeout 40m ${cmd[*]} \"<prompt>\""
  echo "----- prompt -----"
  echo "$prompt"
  exit 0
fi

ts=$(date +%Y%m%d-%H%M%S)
logf="$STATE/agent_logs/$ts.log"
log "agent tick ($phase): $reason -> $logf"
timeout 40m "${cmd[@]}" "$prompt" > "$logf" 2>&1
rc=$?
date +%s > "$STATE/last_tick"
if [ $rc -eq 0 ]; then
  echo "$phase" > "$STATE/last_phase"
  rm -f "$STATE/agent_failures"
else
  fails=$(( $(cat "$STATE/agent_failures" 2>/dev/null || echo 0) + 1 ))
  echo $fails > "$STATE/agent_failures"
  if [ $fails -ge 3 ]; then
    {
      echo "# BLOCKED ($(date '+%F %T'))"
      echo "cursor-agent failed $fails ticks in a row (last exit $rc). Last log: $logf"
      tail -n 20 "$logf"
    } > "$STATE/BLOCKED.md"
  fi
fi
log "agent exit $rc"
