#!/usr/bin/env bash
# Start the autonomous campaign. The only human step; after this it runs alone.
#
#   bash research/start_campaign.sh [--tag dec10] [--no-cron] [--dry-run]
#
# Checks prerequisites, creates and checks out branch autoresearch/<tag> in
# icefall/, writes research/state/START (start time, deadline), initializes
# STATE.md / JOURNAL.md, installs the cron line and runs the first wake.

set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ICEFALL_ROOT=$(cd "$RECIPE_DIR/../../.." && pwd)
cd "$RECIPE_DIR"
export PATH="$HOME/.local/bin:$PATH"

tag=$(date +%b%d | tr '[:upper:]' '[:lower:]')
cron=1
dry=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) tag="$2"; shift 2 ;;
    --no-cron) cron=0; shift ;;
    --dry-run) dry=1; shift ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
STATE="$RECIPE_DIR/research/state"
branch="autoresearch/$tag"

if ! python3 -c "import torch, k2, lhotse" >/dev/null 2>&1; then
  set +u
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate audiotok
  set -u
fi
export PYTHONPATH="${ICEFALL_ROOT}:${RECIPE_DIR}/audiotok"

fail() { echo "start_campaign: $*" >&2; exit 1; }
bash prepare.sh >/dev/null || fail "prepare.sh failed"
[ -s research/data/dev.jsonl.gz ] || python3 research/prepare_research.py
[ -s "$HOME/.cache/gipformer_ckpt/model.pt" ] || fail "missing ~/.cache/gipformer_ckpt/model.pt"
command -v cursor-agent >/dev/null || fail "cursor-agent not on PATH (~/.local/bin)"
if [ -f "$STATE/START" ] && [ ! -f "$STATE/STOP" ]; then fail "a campaign is already running ($STATE/START)"; fi
if ! git -C "$ICEFALL_ROOT" diff --quiet || ! git -C "$ICEFALL_ROOT" diff --cached --quiet; then
  fail "icefall has uncommitted changes; commit or stash them first"
fi
if git -C "$ICEFALL_ROOT" rev-parse --verify -q "$branch" >/dev/null; then
  fail "branch $branch exists; pick another --tag"
fi
echo "GPU memory (pool $(python3 -c "import sys; sys.path.insert(0,'research'); import prepare_research as C; print(C.GPUS)")):"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true

if [ $dry -eq 1 ]; then
  echo "dry-run: would create $branch, write $STATE/START, init STATE.md, install cron=$cron, run wake"
  exit 0
fi

git -C "$ICEFALL_ROOT" checkout -b "$branch"
mkdir -p "$STATE"
rm -f "$STATE/STOP" "$STATE/last_phase" "$STATE/last_tick" "$STATE/next_wake_after" "$STATE/BLOCKED.md"
python3 - "$STATE/START" "$branch" "$(git -C "$ICEFALL_ROOT" rev-parse HEAD)" <<'EOF'
import json, sys, time
sys.path.insert(0, "research")
import prepare_research as C
now = time.time()
json.dump({
    "start_ts": now,
    "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
    "deadline": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now + C.CAMPAIGN_HOURS * 3600)),
    "branch": sys.argv[2],
    "base_sha": sys.argv[3],
}, open(sys.argv[1], "w"), indent=2)
EOF
[ -f "$STATE/STATE.md" ] || sed "s#<autoresearch/tag>#$branch#; s#<date>#$(date '+%F %T')#; s#<sha>#$(git -C "$ICEFALL_ROOT" rev-parse --short HEAD)#" research/templates/STATE.md > "$STATE/STATE.md"
[ -f "$STATE/JOURNAL.md" ] || echo "# JOURNAL (append 3-5 lines per tick)" > "$STATE/JOURNAL.md"
echo "$(date '+%F %T') campaign started on $branch" >> "$STATE/JOURNAL.md"
cat "$STATE/START"

if [ $cron -eq 1 ]; then bash research/install_cron.sh; fi
setsid nohup bash research/wake.sh >> "$STATE/cron.log" 2>&1 < /dev/null &
echo "first wake started (pid $!); follow: tail -f $STATE/cron.log; python3 research/status.py"
