#!/usr/bin/env bash
# Stage 2 from scratch: causal, unfrozen Zipformer, train the whole model
# audiotok_125: tokens at 12.5 Hz (--tokenizer-downsample 2); embeds are upsampled
# back to 25 Hz so the gipformer encoder/decoder/joiner are unchanged.
# end-to-end from random initialization.
#
# No warm start. train.py treats a missing --init-ckpt as training from scratch.
# Nothing is frozen and the Zipformer runs causal/streaming.
#
# Run from anywhere:
#   bash icefall/egs/vi/audiotok_125/stage2_scratch.sh
#
# Override any default, for example:
#   bash icefall/egs/vi/audiotok_125/stage2_scratch.sh --gpus 2,3 --world-size 2 --max-duration 300

set -euo pipefail

ASR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ICEFALL_ROOT=$(cd "$ASR_DIR/../../.." && pwd)

gpus="2,3,4,5,6,7"
world_size=6
num_epochs=20
start_epoch=1
max_duration=1000
master_port=12377
exp_dir="audiotok/exp_stage2_scratch"
bpe_model="data/lang_bpe_2000/bpe.model"
tokenizer_downsample=2
tokenizer_downsample_kernel=2
tokenizer_left_context=64
base_lr=0.045
lr_batches=7500
lr_epochs=3.5
chunk_size="16,32,64,-1"
left_context_frames="64,128,256,-1"

help_message=$(cat <<EOF
Stage 2 from scratch: causal unfrozen Zipformer, random initialization.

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
  --base-lr        from-scratch learning rate (default: $base_lr)
  --lr-batches     Eden batch scale (default: $lr_batches)
  --lr-epochs      Eden epoch scale (default: $lr_epochs)
  --chunk-size     causal chunk sizes (default: $chunk_size)
  --left-context-frames  causal left contexts (default: $left_context_frames)
EOF
)

. "$ASR_DIR/shared/parse_options.sh" || exit 1

if ! command -v python3 >/dev/null; then
  echo "python3 not found" >&2
  exit 1
fi

if ! python3 -c "import torch" >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate audiotok
fi

if [ ! -f "$ASR_DIR/$bpe_model" ]; then
  echo "BPE model not found: $ASR_DIR/$bpe_model" >&2
  echo "Run bash prepare.sh from $ASR_DIR first." >&2
  exit 1
fi

IFS=',' read -r -a gpu_ids <<< "$gpus"
n_gpus=${#gpu_ids[@]}
if [ "$n_gpus" -ne "$world_size" ]; then
  echo "--world-size $world_size does not match --gpus ($n_gpus devices: $gpus)" >&2
  exit 1
fi

cd "$ASR_DIR"
export PYTHONPATH="${ICEFALL_ROOT}:${ASR_DIR}/audiotok${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$gpus"

echo "Stage 2 from scratch"
echo "  cwd:        $ASR_DIR"
echo "  gpus:       $CUDA_VISIBLE_DEVICES  (world-size $world_size)"
echo "  init-ckpt:  none"
echo "  exp-dir:    $exp_dir"
echo "  tokenizer:  downsample $tokenizer_downsample  kernel $tokenizer_downsample_kernel  left-context $tokenizer_left_context  (token rate $(python3 -c "print(25 / $tokenizer_downsample)") Hz)"
echo "  epochs:     $start_epoch-$num_epochs   max-duration: $max_duration"
echo "  lr:         base $base_lr  lr-batches $lr_batches  lr-epochs $lr_epochs"
echo "  causal:     1  chunk-size: $chunk_size  left-context-frames: $left_context_frames"

python3 audiotok/train.py \
  --world-size "$world_size" \
  --num-epochs "$num_epochs" \
  --start-epoch "$start_epoch" \
  --exp-dir "$exp_dir" \
  --bpe-model "$bpe_model" \
  --use-audio-tokenizer 1 \
  --tokenizer-downsample "$tokenizer_downsample" \
  --tokenizer-downsample-kernel "$tokenizer_downsample_kernel" \
  --tokenizer-left-context "$tokenizer_left_context" \
  --base-lr "$base_lr" \
  --lr-batches "$lr_batches" \
  --lr-epochs "$lr_epochs" \
  --use-bf16 1 \
  --causal 1 \
  --chunk-size "$chunk_size" \
  --left-context-frames "$left_context_frames" \
  --max-duration "$max_duration" \
  --master-port "$master_port"
