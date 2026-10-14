#!/usr/bin/env bash
# Stage 2: causal, unfrozen Zipformer, train the whole model end-to-end.
#
# Warm-starts from the Stage-1 checkpoint (audio_tokenizer.* plus the rest).
# Nothing is frozen and the Zipformer runs causal/streaming.
#
# Run from anywhere:
#   bash icefall/egs/vi/ASR/stage2.sh
#
# Override any default, for example:
#   bash icefall/egs/vi/ASR/stage2.sh --gpus 2,3 --world-size 2 --max-duration 300

set -euo pipefail

ASR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ICEFALL_ROOT=$(cd "$ASR_DIR/../../.." && pwd)

gpus="2,3,4,5,6,7"
world_size=6
num_epochs=20
start_epoch=1
max_duration=1000
master_port=12365
exp_dir="audiotok/exp_stage2"
bpe_model="data/lang_bpe_2000/bpe.model"
init_ckpt="audiotok/exp_stage1a/epoch-6.pt"
chunk_size="16,32,64,-1"
left_context_frames="64,128,256,-1"

help_message=$(cat <<EOF
Stage 2 training: causal unfrozen Zipformer, warm-start from Stage 1.

  --gpus           CUDA_VISIBLE_DEVICES (default: $gpus)
  --world-size     DDP processes; must equal the number of GPUs (default: $world_size)
  --num-epochs     (default: $num_epochs)
  --start-epoch    (default: $start_epoch)
  --max-duration   seconds of audio per GPU per batch (default: $max_duration)
  --master-port    DDP port (default: $master_port)
  --exp-dir        (default: $exp_dir)
  --bpe-model      (default: $bpe_model)
  --init-ckpt      Stage-1 checkpoint (default: $init_ckpt)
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

# Resolve init-ckpt relative to ASR_DIR when it is not an absolute path.
case "$init_ckpt" in
  /*) init_ckpt_path="$init_ckpt" ;;
  *)  init_ckpt_path="$ASR_DIR/$init_ckpt" ;;
esac

if [ ! -f "$init_ckpt_path" ]; then
  echo "init checkpoint not found: $init_ckpt_path" >&2
  echo "Run Stage 1 first (bash icefall/egs/vi/ASR/stage1.sh) or pass --init-ckpt." >&2
  exit 1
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

echo "Stage 2"
echo "  cwd:        $ASR_DIR"
echo "  gpus:       $CUDA_VISIBLE_DEVICES  (world-size $world_size)"
echo "  init-ckpt:  $init_ckpt_path"
echo "  exp-dir:    $exp_dir"
echo "  epochs:     $start_epoch-$num_epochs   max-duration: $max_duration"
echo "  causal:     1  chunk-size: $chunk_size  left-context-frames: $left_context_frames"

python3 audiotok/train.py \
  --world-size "$world_size" \
  --num-epochs "$num_epochs" \
  --start-epoch "$start_epoch" \
  --exp-dir "$exp_dir" \
  --bpe-model "$bpe_model" \
  --use-audio-tokenizer 1 \
  --base-lr 0.0045 \
  --lr-batches 15000 \
  --lr-epochs 6 \
  --use-bf16 1 \
  --causal 1 \
  --chunk-size "$chunk_size" \
  --left-context-frames "$left_context_frames" \
  --init-ckpt "$init_ckpt_path" \
  --max-duration "$max_duration" \
  --master-port "$master_port"
