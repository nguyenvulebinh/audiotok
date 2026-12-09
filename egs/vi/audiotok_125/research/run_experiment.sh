#!/usr/bin/env bash
# Manual single L1 experiment outside the scheduler. READ-ONLY for the agent.
# (The campaign uses research/submit.py + research/scheduler.py instead.)
#
# Builds an L1 job JSON for the current HEAD + research/config.sh EXTRA_FLAGS and
# runs research/run_job.sh on GPU $GPU from config.sh, in the foreground.
#
#   bash research/run_experiment.sh                       # seed 42, PROXY_BATCHES
#   bash research/run_experiment.sh --seed 43 --batches 200 --extra "--fsq-levels 4,4,4,4,4"
#   bash research/run_experiment.sh --dry-run

set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ICEFALL_ROOT=$(cd "$RECIPE_DIR/../../.." && pwd)
cd "$RECIPE_DIR"

dry_run=0
seed=""
batches=0
extra=""
desc="manual"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry_run=1; shift ;;
    --seed) seed="$2"; shift 2 ;;
    --batches) batches="$2"; shift 2 ;;
    --extra) extra="$2"; shift 2 ;;
    --desc) desc="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done

# shellcheck disable=SC1091
source research/config.sh
if ! python3 -c "import torch, k2, lhotse" >/dev/null 2>&1; then
  set +u
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate audiotok
  set -u
fi
export PYTHONPATH="${ICEFALL_ROOT}:${RECIPE_DIR}/audiotok${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$GPU"

tmp=$(mktemp --suffix .json)
args=(--kind L1 --desc "$desc" --extra "$EXTRA_FLAGS $extra" --batches "$batches" --out "$tmp")
if [ -n "$seed" ]; then args+=(--seed "$seed"); fi
if [ $dry_run -eq 1 ]; then args+=(--no-tag); fi
job_id=$(python3 research/submit.py "${args[@]}")
echo "job: $job_id  (GPU $GPU)"

if [ $dry_run -eq 1 ]; then
  bash research/run_job.sh "$tmp" --dry-run
  rm -f "$tmp"
  exit 0
fi
run_dir="research/runs/$job_id"
mkdir -p "$run_dir"
set +e
bash research/run_job.sh "$tmp" > "$run_dir/run.log" 2>&1
status=$?
set -e
rm -f "$tmp"
echo "exit status $status; summary: grep -E '^(dev_wer|gates):' $run_dir/run.log $run_dir/summary.txt"
exit $status
