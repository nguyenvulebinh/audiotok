# Shared setup for stage1.sh / stage2.sh / stage3.sh. Source it after the stage
# defaults and `. shared/parse_options.sh`. It expects these variables:
#   RECIPE_DIR gpus world_size num_epochs start_epoch max_duration master_port
#   exp_dir bpe_model tokenizer_downsample tokenizer_downsample_kernel
#   tokenizer_left_context fsq_levels tokenizer_num_layers tokenizer_heads
#   dry_run code_dir extra
# code_dir: the audiotok/ code to run (default audiotok). extra: flags appended
# to train.py (later flags win).

ICEFALL_ROOT=$(cd "$RECIPE_DIR/../../.." && pwd)

# Use the current Python when it already has torch. Otherwise activate the
# audiotok conda env, same as egs/vi/ASR.
if ! python3 -c "import torch" >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate audiotok
fi

# resolve_ckpt PATH HINT: sets INIT_CKPT_PATH (relative paths are taken from the
# recipe dir). A missing file is an error, or only a warning with --dry-run 1.
resolve_ckpt() {
  case "$1" in
    /*) INIT_CKPT_PATH="$1" ;;
    *)  INIT_CKPT_PATH="$RECIPE_DIR/$1" ;;
  esac
  if [ ! -f "$INIT_CKPT_PATH" ]; then
    echo "init checkpoint not found: $INIT_CKPT_PATH" >&2
    echo "$2" >&2
    if [ "$dry_run" != "1" ]; then
      exit 1
    fi
    echo "(--dry-run 1: continuing)" >&2
  fi
}

if [ ! -f "$RECIPE_DIR/$bpe_model" ]; then
  echo "BPE model not found: $RECIPE_DIR/$bpe_model" >&2
  echo "Run bash prepare.sh from $RECIPE_DIR first." >&2
  exit 1
fi

IFS=',' read -r -a gpu_ids <<< "$gpus"
if [ "${#gpu_ids[@]}" -ne "$world_size" ]; then
  echo "--world-size $world_size does not match --gpus (${#gpu_ids[@]} devices: $gpus)" >&2
  exit 1
fi

cd "$RECIPE_DIR"
case "$code_dir" in
  /*) ;;
  *)  code_dir="$RECIPE_DIR/$code_dir" ;;
esac
if [ ! -f "$code_dir/train.py" ]; then
  echo "train.py not found in --code-dir $code_dir" >&2
  exit 1
fi
export PYTHONPATH="${ICEFALL_ROOT}:${code_dir}${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$gpus"

TOKENIZER_FLAGS=(
  --use-audio-tokenizer 1
  --tokenizer-downsample "$tokenizer_downsample"
  --tokenizer-downsample-kernel "$tokenizer_downsample_kernel"
  --tokenizer-left-context "$tokenizer_left_context"
  --fsq-levels "$fsq_levels"
  --tokenizer-num-layers "$tokenizer_num_layers"
  --tokenizer-heads "$tokenizer_heads"
)

# print_header NAME [extra lines...]
print_header() {
  echo "$1"
  shift
  echo "  cwd:        $RECIPE_DIR"
  echo "  gpus:       $CUDA_VISIBLE_DEVICES  (world-size $world_size)"
  echo "  exp-dir:    $exp_dir"
  echo "  tokenizer:  downsample $tokenizer_downsample  kernel $tokenizer_downsample_kernel  left-context $tokenizer_left_context  layers $tokenizer_num_layers  heads $tokenizer_heads  fsq-levels $fsq_levels  (token rate $(python3 -c "print(25 / $tokenizer_downsample)") Hz)"
  echo "  epochs:     $start_epoch-$num_epochs   max-duration: $max_duration"
  local line
  for line in "$@"; do
    echo "  $line"
  done
}

# run_train STAGE_FLAGS...: train.py with the shared flags plus the stage flags.
# --dry-run 1 prints the command and exits without training.
run_train() {
  local extra_flags=()
  read -r -a extra_flags <<< "$extra"
  local cmd=(
    python3 "$code_dir/train.py"
    --world-size "$world_size"
    --num-epochs "$num_epochs"
    --start-epoch "$start_epoch"
    --exp-dir "$exp_dir"
    --bpe-model "$bpe_model"
    "${TOKENIZER_FLAGS[@]}"
    --use-bf16 1
    --max-duration "$max_duration"
    --master-port "$master_port"
    "$@"
    ${extra_flags[@]+"${extra_flags[@]}"}
  )
  if [ "$dry_run" = "1" ]; then
    echo "dry-run:"
    printf ' %s' "${cmd[@]}"
    echo
    exit 0
  fi
  exec "${cmd[@]}"
}
