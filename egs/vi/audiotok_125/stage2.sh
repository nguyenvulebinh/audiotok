#!/usr/bin/env bash
# Stage 2: full fine-tune (nothing frozen), non-causal (full attention).
#
# Warm-starts from the Stage-1 checkpoint (audio_tokenizer.* plus the rest).
# Same settings as ../ASR stage1a.sh. Next: stage3.sh.
#
# Run from anywhere:
#   bash icefall/egs/vi/audiotok_125/stage2.sh
#   bash icefall/egs/vi/audiotok_125/stage2.sh --gpus 2,3 --world-size 2 --max-duration 300
#   bash icefall/egs/vi/audiotok_125/stage2.sh --dry-run 1

set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

gpus="2,3,4,5,6,7"
world_size=6
num_epochs=6
start_epoch=1
max_duration=1000
master_port=12375
exp_dir="audiotok/exp_stage2"
bpe_model="data/lang_bpe_2000/bpe.model"
tokenizer_downsample=2
tokenizer_downsample_kernel=2
tokenizer_left_context=64
fsq_levels="4,4,4,4,4,4,4"
tokenizer_num_layers=2
tokenizer_heads=8
init_ckpt="audiotok/exp_stage1/epoch-10.pt"
base_lr=0.0045
lr_batches=15000
lr_epochs=2
dry_run=0
code_dir="audiotok"
extra=""

help_message=$(cat <<EOF
Stage 2: full fine-tune, non-causal, warm-start from Stage 1.

  --gpus           CUDA_VISIBLE_DEVICES (default: $gpus)
  --world-size     DDP processes; must equal the number of GPUs (default: $world_size)
  --num-epochs     (default: $num_epochs)
  --start-epoch    (default: $start_epoch)
  --max-duration   seconds of audio per GPU per batch (default: $max_duration)
  --master-port    DDP port (default: $master_port)
  --exp-dir        (default: $exp_dir)
  --bpe-model      (default: $bpe_model)
  --tokenizer-downsample         token-rate reduction, 2 = 12.5 Hz (default: $tokenizer_downsample)
  --tokenizer-downsample-kernel  2 = non-overlapping, 4 = causal overlap + down_cache (default: $tokenizer_downsample_kernel)
  --tokenizer-left-context       post-quantizer conformer left context in tokens (default: $tokenizer_left_context)
  --fsq-levels     FSQ levels; codebook size is the product (default: $fsq_levels)
  --tokenizer-num-layers         post-quantizer conformer layers (default: $tokenizer_num_layers)
  --tokenizer-heads              attention heads in the post-quantizer conformer (default: $tokenizer_heads)
  --init-ckpt      Stage-1 checkpoint (default: $init_ckpt)
  --base-lr        (default: $base_lr)
  --lr-batches     Eden batch scale (default: $lr_batches)
  --lr-epochs      Eden epoch scale (default: $lr_epochs)
  --code-dir       audiotok/ code to run, e.g. a git snapshot (default: $code_dir)
  --extra          extra train.py flags, appended last (default: none)
  --dry-run        1 = print the train.py command and exit (default: $dry_run)
EOF
)

. "$RECIPE_DIR/shared/parse_options.sh" || exit 1
. "$RECIPE_DIR/common.sh"

resolve_ckpt "$init_ckpt" "Run Stage 1 first (bash icefall/egs/vi/audiotok_125/stage1.sh) or pass --init-ckpt."

print_header "Stage 2" \
  "init-ckpt:  $INIT_CKPT_PATH" \
  "lr:         base $base_lr  lr-batches $lr_batches  lr-epochs $lr_epochs" \
  "causal:     0  (full fine-tune)"

run_train \
  --base-lr "$base_lr" \
  --lr-batches "$lr_batches" \
  --lr-epochs "$lr_epochs" \
  --causal 0 \
  --init-ckpt "$INIT_CKPT_PATH"
