#!/usr/bin/env bash
# Stage 1: frozen gipformer encoder, decoder and joiner (RNN-T); train only
# AudioTokenizerBottleneck. Non-causal (full attention).
#
# audiotok_125: tokens at 12.5 Hz (--tokenizer-downsample 2); embeds are upsampled
# back to 25 Hz so the gipformer encoder/decoder/joiner are unchanged.
# Warm-start is gipformer1.5 model.pt. Next: stage2.sh.
#
# Run from anywhere:
#   bash icefall/egs/vi/audiotok_125/stage1.sh
#   bash icefall/egs/vi/audiotok_125/stage1.sh --gpus 2,3 --world-size 2 --max-duration 300
#   bash icefall/egs/vi/audiotok_125/stage1.sh --dry-run 1

set -euo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

gpus="2,3,4,5,6,7"
world_size=6
num_epochs=10
start_epoch=1
max_duration=2000
master_port=12374
exp_dir="audiotok/exp_stage1"
bpe_model="data/lang_bpe_2000/bpe.model"
tokenizer_downsample=2
tokenizer_downsample_kernel=2
tokenizer_left_context=64
fsq_levels="4,4,4,4,4,4,4"
tokenizer_num_layers=2
tokenizer_heads=8
base_lr=0.02
init_ckpt="${HOME}/.cache/gipformer_ckpt/model.pt"
dry_run=0
code_dir="audiotok"
extra=""

help_message=$(cat <<EOF
Stage 1: frozen gipformer (encoder, decoder, joiner), train the tokenizer only, non-causal.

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
  --base-lr        tokenizer-only learning rate (default: $base_lr)
  --init-ckpt      gipformer1.5 model.pt (default: $init_ckpt)
  --code-dir       audiotok/ code to run, e.g. a git snapshot (default: $code_dir)
  --extra          extra train.py flags, appended last (default: none)
  --dry-run        1 = print the train.py command and exit (default: $dry_run)
EOF
)

. "$RECIPE_DIR/shared/parse_options.sh" || exit 1
. "$RECIPE_DIR/common.sh"

resolve_ckpt "$init_ckpt" "Download g-group-ai-lab/gipformer1.5-68M-rnnt model.pt and pass --init-ckpt."

print_header "Stage 1" \
  "init-ckpt:  $INIT_CKPT_PATH" \
  "lr:         base $base_lr" \
  "frozen:     encoder_embed, encoder, decoder, joiner (train audio_tokenizer only)" \
  "causal:     0"

run_train \
  --base-lr "$base_lr" \
  --causal 0 \
  --freeze-pretrained 1 \
  --init-ckpt "$INIT_CKPT_PATH"
