#!/usr/bin/env bash
# FIXED experiment runner for the audiotok_125 autoresearch loop. READ-ONLY for the agent.
#
# One experiment = proxy training (Stage-1 style, frozen gipformer, fixed batch
# budget) + research/evaluate.py (correctness gate, full-dev WER, token stats).
# Everything goes to research/runs/<run-id>/run.log; the summary block is also
# written to research/runs/<run-id>/summary.txt.
#
# Usage (from anywhere):
#   bash research/run_experiment.sh                 # run-id = git short hash
#   bash research/run_experiment.sh --seed 43       # run-id = <hash>-s43
#   bash research/run_experiment.sh --run-id b0-s44 --seed 44
#   bash research/run_experiment.sh --extra "--tokenizer-downsample 1" --run-id r25-proxy
#   bash research/run_experiment.sh --dry-run       # print commands, check paths, no training
#   bash research/run_experiment.sh --batches 200 --run-id smoke   # calibration/smoke only

set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ICEFALL_ROOT=$(cd "$RECIPE_DIR/../../.." && pwd)
cd "$RECIPE_DIR"

dry_run=0
run_id=""
seed=""
batches=""
extra=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry_run=1; shift ;;
    --run-id) run_id="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --batches) batches="$2"; shift 2 ;;
    --extra) extra="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done

# shellcheck disable=SC1091
source research/config.sh

if ! python3 -c "import torch, k2, lhotse" >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate audiotok
fi
export PYTHONPATH="${ICEFALL_ROOT}:${RECIPE_DIR}/audiotok${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$GPU"

const() { python3 -c "import sys; sys.path.insert(0, 'research'); import prepare_research as C; print($1)"; }
PROXY_BATCHES=$(const C.PROXY_BATCHES)
PROXY_TIMEOUT_MIN=$(const C.PROXY_TIMEOUT_MIN)
PROXY_SEED=$(const C.PROXY_SEED)
TRAIN_FLAGS=$(const "' '.join(C.PROXY_TRAIN_FLAGS)")
DEV_CUTS=$(const C.DEV_CUTS)
INIT_CKPT=$(const C.INIT_CKPT)

seed=${seed:-$PROXY_SEED}
batches=${batches:-$PROXY_BATCHES}
if [ -z "$run_id" ]; then
  run_id=$(git rev-parse --short=7 HEAD 2>/dev/null || date +%Y%m%d-%H%M%S)
  if [ "$seed" != "$PROXY_SEED" ]; then run_id="${run_id}-s${seed}"; fi
fi
run_dir="research/runs/$run_id"

flags="$EXTRA_FLAGS $extra"
train_cmd="python3 audiotok/train.py $TRAIN_FLAGS --seed $seed --exp-dir $run_dir --max-train-batches $batches $flags"
eval_cmd="python3 research/evaluate.py --checkpoint $run_dir/proxy-final.pt --name $run_id --summary-file $run_dir/summary.txt $flags"

check() {
  local ok=1
  for f in "$INIT_CKPT" "$DEV_CUTS" data/lang_bpe_2000/bpe.model \
           data/fbank/vi_cuts_train_s1.jsonl.gz data/fbank/vi_cuts_test_s1.jsonl.gz; do
    if [ ! -s "$f" ]; then echo "missing: $f" >&2; ok=0; fi
  done
  if [ -z "${GPU:-}" ]; then echo "GPU is not set in research/config.sh" >&2; ok=0; fi
  if command -v nvidia-smi >/dev/null; then
    echo "GPU $GPU: $(nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv,noheader)"
  fi
  [ $ok -eq 1 ]
}

echo "run-id:   $run_id   (seed $seed, batches $batches, timeout ${PROXY_TIMEOUT_MIN} min)"
echo "run-dir:  $run_dir"
echo "train:    $train_cmd"
echo "eval:     $eval_cmd"

if [ $dry_run -eq 1 ]; then
  check && echo "dry-run: all paths exist" && exit 0
  exit 1
fi
check

if [ -e "$run_dir/proxy-final.pt" ] || [ -e "$run_dir/run.log" ]; then
  echo "$run_dir already exists; pass a new --run-id or delete it" >&2
  exit 1
fi
mkdir -p "$run_dir"
cat > "$run_dir/cmd.sh" <<EOF
set -euo pipefail
$train_cmd
$eval_cmd
EOF

start=$(date +%s)
set +e
timeout "${PROXY_TIMEOUT_MIN}m" bash "$run_dir/cmd.sh" > "$run_dir/run.log" 2>&1
status=$?
set -e
echo "elapsed_minutes: $(( ($(date +%s) - start) / 60 ))" >> "$run_dir/run.log"
if [ $status -eq 124 ]; then
  echo "TIMEOUT after ${PROXY_TIMEOUT_MIN} min" >> "$run_dir/run.log"
fi
echo "exit status $status; summary: grep '^dev_wer:' $run_dir/run.log"
exit $status
