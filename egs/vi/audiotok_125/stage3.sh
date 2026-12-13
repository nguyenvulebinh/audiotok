#!/usr/bin/env bash
# Stage 3 (target): full fine-tune, causal (streaming chunks).
#
# Warm-starts from the Stage-2 checkpoint. Same settings as ../ASR stage2.sh,
# whose exp_stage2 is TARGET25. --from-scratch 1 trains the same causal model
# from random initialization instead (no --init-ckpt, from-scratch Eden lr).
#
# Run from anywhere:
#   bash icefall/egs/vi/audiotok_125/stage3.sh
#   bash icefall/egs/vi/audiotok_125/stage3.sh --from-scratch 1
#   bash icefall/egs/vi/audiotok_125/stage3.sh --gpus 2,3 --world-size 2 --dry-run 1

set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

gpus="2,3,4,5,6,7"
world_size=6
num_epochs=20
start_epoch=1
max_duration=1000
master_port=12376
bpe_model="data/lang_bpe_2000/bpe.model"
tokenizer_downsample=2
tokenizer_downsample_kernel=2
tokenizer_left_context=64
fsq_levels="4,4,4,4,4,4,4"
tokenizer_num_layers=2
tokenizer_heads=8
chunk_size="16,32,64,-1"
left_context_frames="64,128,256,-1"
from_scratch=0
dry_run=0
code_dir="audiotok"
extra=""
# Empty means "pick by mode" after option parsing; an explicit value always wins.
exp_dir=""
init_ckpt=""
base_lr=""
lr_batches=""
lr_epochs=""

help_message=$(cat <<EOF
Stage 3 (target): full fine-tune, causal, warm-start from Stage 2.

  --gpus           CUDA_VISIBLE_DEVICES (default: $gpus)
  --world-size     DDP processes; must equal the number of GPUs (default: $world_size)
  --num-epochs     (default: $num_epochs)
  --start-epoch    (default: $start_epoch)
  --max-duration   seconds of audio per GPU per batch (default: $max_duration)
  --master-port    DDP port (default: $master_port)
  --exp-dir        (default: audiotok/exp_stage3, or audiotok/exp_stage3_scratch)
  --bpe-model      (default: $bpe_model)
  --tokenizer-downsample         token-rate reduction, 2 = 12.5 Hz (default: $tokenizer_downsample)
  --tokenizer-downsample-kernel  2 = non-overlapping, 4 = causal overlap + down_cache (default: $tokenizer_downsample_kernel)
  --tokenizer-left-context       post-quantizer conformer left context in tokens (default: $tokenizer_left_context)
  --fsq-levels     FSQ levels; codebook size is the product (default: $fsq_levels)
  --tokenizer-num-layers         post-quantizer conformer layers (default: $tokenizer_num_layers)
  --tokenizer-heads              attention heads in the post-quantizer conformer (default: $tokenizer_heads)
  --chunk-size     causal chunk sizes, multiples of 4 (default: $chunk_size)
  --left-context-frames  causal left contexts (default: $left_context_frames)
  --init-ckpt      Stage-2 checkpoint (default: audiotok/exp_stage2/epoch-6.pt; unused with --from-scratch 1)
  --base-lr        (default: 0.0045, or 0.045 with --from-scratch 1)
  --lr-batches     Eden batch scale (default: 15000, or 7500 with --from-scratch 1)
  --lr-epochs      Eden epoch scale (default: 6, or 3.5 with --from-scratch 1)
  --from-scratch   1 = random initialization instead of the Stage-2 warm start (default: $from_scratch)
  --code-dir       audiotok/ code to run, e.g. a git snapshot (default: $code_dir)
  --extra          extra train.py flags, appended last (default: none)
  --dry-run        1 = print the train.py command and exit (default: $dry_run)
EOF
)

. "$RECIPE_DIR/shared/parse_options.sh" || exit 1

if [ "$from_scratch" = "1" ]; then
  exp_dir=${exp_dir:-audiotok/exp_stage3_scratch}
  base_lr=${base_lr:-0.045}
  lr_batches=${lr_batches:-7500}
  lr_epochs=${lr_epochs:-3.5}
else
  exp_dir=${exp_dir:-audiotok/exp_stage3}
  init_ckpt=${init_ckpt:-audiotok/exp_stage2/epoch-6.pt}
  base_lr=${base_lr:-0.0045}
  lr_batches=${lr_batches:-15000}
  lr_epochs=${lr_epochs:-6}
fi

. "$RECIPE_DIR/common.sh"

init_flags=()
if [ "$from_scratch" = "1" ]; then
  if [ -n "$init_ckpt" ]; then
    echo "--from-scratch 1 ignores --init-ckpt $init_ckpt" >&2
  fi
  init_desc="none (from scratch)"
else
  resolve_ckpt "$init_ckpt" "Run Stage 2 first (bash icefall/egs/vi/audiotok_125/stage2.sh) or pass --init-ckpt."
  init_flags=(--init-ckpt "$INIT_CKPT_PATH")
  init_desc="$INIT_CKPT_PATH"
fi

print_header "Stage 3" \
  "init-ckpt:  $init_desc" \
  "lr:         base $base_lr  lr-batches $lr_batches  lr-epochs $lr_epochs" \
  "causal:     1  chunk-size: $chunk_size  left-context-frames: $left_context_frames"

run_train \
  --base-lr "$base_lr" \
  --lr-batches "$lr_batches" \
  --lr-epochs "$lr_epochs" \
  --causal 1 \
  --chunk-size "$chunk_size" \
  --left-context-frames "$left_context_frames" \
  ${init_flags[@]+"${init_flags[@]}"}
