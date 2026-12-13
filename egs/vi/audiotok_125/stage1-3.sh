#!/usr/bin/env bash
# Stage 1, then Stage 3. Stage 2 is not run.
#
# Stage 1 trains the tokenizer for 5 epochs (frozen gipformer, non-causal).
# Stage 3 trains the causal model for 10 epochs, warm-started from that
# Stage-1 checkpoint (epoch-5.pt). Learning rates stay the stage defaults:
# 0.02 for Stage 1, 0.0045 for Stage 3.
#
# Run from anywhere:
#   bash icefall/egs/vi/audiotok_125/stage1-3.sh
#   bash icefall/egs/vi/audiotok_125/stage1-3.sh --gpus 2,3 --world-size 2
#   bash icefall/egs/vi/audiotok_125/stage1-3.sh --dry-run 1

set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

gpus="2,3,4,5,6,7"
world_size=6
stage1_epochs=5
stage3_epochs=10
stage1_exp="audiotok/exp_stage1-3/stage1"
stage3_exp="audiotok/exp_stage1-3/stage3"
# Empty keeps each stage's own default (Stage 1: 2000, Stage 3: 1000).
max_duration=""
stage1_port=12374
stage3_port=12376
dry_run=0
code_dir="audiotok"
extra=""

help_message=$(cat <<EOF
Stage 1 (5 epochs) then Stage 3 (10 epochs). Skips Stage 2.
Stage 3 warm-starts from Stage 1's last checkpoint.

  --gpus            CUDA_VISIBLE_DEVICES for both stages (default: $gpus)
  --world-size      DDP processes; must equal the number of GPUs (default: $world_size)
  --stage1-epochs   (default: $stage1_epochs)
  --stage3-epochs   (default: $stage3_epochs)
  --stage1-exp      (default: $stage1_exp)
  --stage3-exp      (default: $stage3_exp)
  --max-duration    seconds of audio per GPU per batch, both stages (default: stage defaults)
  --stage1-port     DDP port for Stage 1 (default: $stage1_port)
  --stage3-port     DDP port for Stage 3 (default: $stage3_port)
  --code-dir        audiotok/ code to run (default: $code_dir)
  --extra           extra train.py flags, appended last on both stages (default: none)
  --dry-run         1 = print both train.py commands and exit (default: $dry_run)
EOF
)

. "$RECIPE_DIR/shared/parse_options.sh" || exit 1

duration_args=()
if [ -n "$max_duration" ]; then
  duration_args=(--max-duration "$max_duration")
fi

stage1_ckpt="${stage1_exp}/epoch-${stage1_epochs}.pt"

echo "Stage 1 then Stage 3 (Stage 2 skipped)"
echo "  stage1:  $stage1_epochs epochs  ->  $stage1_exp"
echo "  stage3:  $stage3_epochs epochs  <-  $stage1_ckpt"
echo "           ->  $stage3_exp"

bash "$RECIPE_DIR/stage1.sh" \
  --gpus "$gpus" \
  --world-size "$world_size" \
  --num-epochs "$stage1_epochs" \
  --exp-dir "$stage1_exp" \
  --master-port "$stage1_port" \
  --code-dir "$code_dir" \
  --extra "$extra" \
  --dry-run "$dry_run" \
  ${duration_args[@]+"${duration_args[@]}"}

bash "$RECIPE_DIR/stage3.sh" \
  --gpus "$gpus" \
  --world-size "$world_size" \
  --num-epochs "$stage3_epochs" \
  --exp-dir "$stage3_exp" \
  --init-ckpt "$stage1_ckpt" \
  --master-port "$stage3_port" \
  --code-dir "$code_dir" \
  --extra "$extra" \
  --dry-run "$dry_run" \
  ${duration_args[@]+"${duration_args[@]}"}
