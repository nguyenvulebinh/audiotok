#!/usr/bin/env bash
# FIXED job runner for the audiotok_125 campaign. READ-ONLY for the research agent.
#
#   bash research/run_job.sh <job.json> [--dry-run]
#
# Called by research/scheduler.py with CUDA_VISIBLE_DEVICES set to the assigned
# physical GPUs. The job's code is the git snapshot of its "sha"
# (egs/vi/audiotok_125/audiotok extracted into <run-dir>/code), so several code
# versions can train at once. Writes <run-dir>/run.log (by the caller),
# <run-dir>/summary.txt and <run-dir>/exit_code.
#
# Kinds:
#   L1    Stage-1 proxy (frozen gipformer, non-causal, fixed batches) + offline eval
#   L2    init from the parent L1 proxy-final.pt, nothing frozen, causal, fixed
#         batches (+ a non-causal full fine-tune first for l2_mode=s1s2s3)
#         + streaming eval (chunk 32, left 256)
#   L3    shortened stage1.sh -> stage2.sh (optional) -> stage3.sh on the assigned
#         GPUs + streaming eval at the listed Stage-3 epochs
#   EVAL  streaming eval of existing epoch checkpoints (e.g. the TARGET25 curve)
#   NOOP  sleep, for testing the scheduler

set -uo pipefail

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ICEFALL_ROOT=$(cd "$RECIPE_DIR/../../.." && pwd)
cd "$RECIPE_DIR"

job_json=$(readlink -f "$1")
dry=0
if [ "${2:-}" = "--dry-run" ]; then dry=1; fi

if ! python3 -c "import torch, k2, lhotse" >/dev/null 2>&1; then
  set +u
  # shellcheck disable=SC1091
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate audiotok
  set -u
fi

jf() {
  python3 - "$job_json" "$1" <<'EOF'
import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."):
    v = v.get(k, "") if isinstance(v, dict) else ""
if isinstance(v, bool):
    print(1 if v else 0)
elif isinstance(v, list):
    print(" ".join(str(x) for x in v))
else:
    print(v)
EOF
}
const() { python3 -c "import sys; sys.path.insert(0, 'research'); import prepare_research as C; print($1)"; }

id=$(jf id)
kind=$(jf kind)
sha=$(jf sha)
extra=$(jf extra)
seed=$(jf seed)
parent=$(jf parent)
skip_gates=$(jf skip_gates)
runs_root=${AUDIOTOK125_RUNS_DIR:-$RECIPE_DIR/research/runs}
run_dir="$runs_root/$id"
read -r -a EXTRA <<< "$extra"
# L2/L3 use their own full fine-tune learning rates: drop any --base-lr from --extra.
EXTRA_NOLR=()
skip_next=0
for t in ${EXTRA[@]+"${EXTRA[@]}"}; do
  if [ $skip_next -eq 1 ]; then skip_next=0; continue; fi
  case "$t" in
    --base-lr) skip_next=1 ;;
    --base-lr=*) ;;
    *) EXTRA_NOLR+=("$t") ;;
  esac
done
extra_nolr="${EXTRA_NOLR[*]+${EXTRA_NOLR[*]}}"
SKIP=()
if [ "$skip_gates" = "1" ]; then SKIP=(--skip-gates 1); fi

if [ $dry -eq 0 ]; then
  mkdir -p "$run_dir"
  cp "$job_json" "$run_dir/job.json"
  trap 'echo $? > "$run_dir/exit_code"' EXIT
fi

run() {
  echo "+ $*"
  if [ $dry -eq 1 ]; then return 0; fi
  "$@"
}

code_dir="$RECIPE_DIR/audiotok"
if [ -n "$sha" ]; then
  code_dir="$run_dir/code/egs/vi/audiotok_125/audiotok"
  echo "+ git archive $sha egs/vi/audiotok_125/audiotok | tar -x -C $run_dir/code"
  if [ $dry -eq 0 ]; then
    mkdir -p "$run_dir/code"
    git -C "$ICEFALL_ROOT" archive "$sha" egs/vi/audiotok_125/audiotok | tar -x -C "$run_dir/code" || exit 3
  fi
fi
export PYTHONPATH="${ICEFALL_ROOT}:${code_dir}"
export AUDIOTOK_CODE_DIR="$code_dir"
EVAL_STREAM=(--causal 1 --chunk-size "$(const C.EVAL_CHUNK_SIZE)" --left-context-frames "$(const C.EVAL_LEFT_CONTEXT_FRAMES)")

echo "job $id kind $kind sha ${sha:0:9} gpus ${CUDA_VISIBLE_DEVICES:-unset}"
echo "extra: $extra"
date

case "$kind" in
  L1)
    read -r -a TRAIN_FLAGS <<< "$(const "' '.join(C.PROXY_TRAIN_FLAGS)")"
    run python3 "$code_dir/train.py" "${TRAIN_FLAGS[@]}" --seed "$seed" \
      --exp-dir "$run_dir" --max-train-batches "$(jf params.batches)" "${EXTRA[@]}" || exit $?
    run python3 research/evaluate.py --checkpoint "$run_dir/proxy-final.pt" --level L1 \
      --name "$id" --summary-file "$run_dir/summary.txt" "${EXTRA[@]}" "${SKIP[@]}" || exit $?
    ;;

  L2)
    read -r -a L2_FLAGS <<< "$(const "' '.join(C.L2_TRAIN_FLAGS)")"
    init="$runs_root/$parent/proxy-final.pt"
    if [ ! -f "$init" ]; then
      echo "parent checkpoint missing: $init" >&2
      if [ $dry -eq 0 ]; then exit 4; fi
    fi
    l2_lr=$(jf params.base_lr)
    L2_FLAGS+=(--base-lr "${l2_lr:-0.0045}")
    if [ "$(jf params.l2_mode)" = "s1s2s3" ]; then
      run python3 "$code_dir/train.py" "${L2_FLAGS[@]}" --causal 0 --init-ckpt "$init" \
        --seed "$seed" --exp-dir "$run_dir/s2" --max-train-batches "$(jf params.s2_batches)" \
        ${EXTRA_NOLR[@]+"${EXTRA_NOLR[@]}"} || exit $?
      init="$run_dir/s2/proxy-final.pt"
    fi
    run python3 "$code_dir/train.py" "${L2_FLAGS[@]}" --causal 1 \
      --chunk-size "$(jf params.chunk_size)" --left-context-frames "$(jf params.left_context_frames)" \
      --init-ckpt "$init" --seed "$seed" --exp-dir "$run_dir/l2" \
      --max-train-batches "$(jf params.batches)" ${EXTRA_NOLR[@]+"${EXTRA_NOLR[@]}"} || exit $?
    run python3 research/evaluate.py --mode streaming --checkpoint "$run_dir/l2/proxy-final.pt" \
      "${EVAL_STREAM[@]}" --level L2 --name "$id" --summary-file "$run_dir/summary.txt" \
      ${EXTRA_NOLR[@]+"${EXTRA_NOLR[@]}"} "${SKIP[@]}" || exit $?
    ;;

  L3)
    gpus=${CUDA_VISIBLE_DEVICES:?L3 needs CUDA_VISIBLE_DEVICES}
    IFS=',' read -r -a gpu_ids <<< "$gpus"
    n=${#gpu_ids[@]}
    num=$((10#$(echo "$id" | sed -E 's/^j0*([0-9]+).*/\1/')))
    port=$((13000 + (num % 300) * 3))
    s1=$(jf params.s1_epochs); s2=$(jf params.s2_epochs); s3=$(jf params.s3_epochs)
    common=(--gpus "$gpus" --world-size "$n" --extra "$extra_nolr" --code-dir "$code_dir")
    run bash stage1.sh "${common[@]}" --num-epochs "$s1" --exp-dir "$run_dir/s1" \
      --master-port "$port" || exit $?
    s3_init="$run_dir/s1/epoch-$s1.pt"
    if [ "$s2" -gt 0 ]; then
      run bash stage2.sh "${common[@]}" --num-epochs "$s2" --exp-dir "$run_dir/s2" \
        --init-ckpt "$s3_init" --master-port $((port + 1)) || exit $?
      s3_init="$run_dir/s2/epoch-$s2.pt"
    fi
    run bash stage3.sh "${common[@]}" --num-epochs "$s3" --exp-dir "$run_dir/s3" \
      --init-ckpt "$s3_init" --master-port $((port + 2))
    s3_rc=$?
    # Evaluate whatever Stage-3 epochs exist, even after a failure or timeout.
    export CUDA_VISIBLE_DEVICES="${gpu_ids[0]}"
    if [ $dry -eq 0 ]; then : > "$run_dir/summary.txt.tmp"; fi
    for e in $(jf params.eval_epochs); do
      if [ $dry -eq 0 ] && [ ! -f "$run_dir/s3/epoch-$e.pt" ]; then continue; fi
      run python3 research/evaluate.py --mode streaming --exp-dir "$run_dir/s3" --epoch "$e" \
        --avg "$(const "C.l3_avg($e)")" --use-averaged-model 1 "${EVAL_STREAM[@]}" \
        --level L3 --name "$id-e$e" --summary-file "$run_dir/summary-e$e.txt" \
        ${EXTRA_NOLR[@]+"${EXTRA_NOLR[@]}"} "${SKIP[@]}"
      if [ $dry -eq 0 ] && [ -f "$run_dir/summary-e$e.txt" ]; then
        cat "$run_dir/summary-e$e.txt" >> "$run_dir/summary.txt.tmp"
      fi
    done
    if [ $dry -eq 0 ]; then mv "$run_dir/summary.txt.tmp" "$run_dir/summary.txt"; fi
    exit $s3_rc
    ;;

  EVAL)
    read -r -a EVAL_FLAGS <<< "$(jf params.eval_flags)"
    exp_dir=$(jf params.exp_dir)
    if [ $dry -eq 0 ]; then : > "$run_dir/summary.txt.tmp"; fi
    rc=0
    for e in $(jf params.epochs); do
      run python3 research/evaluate.py --mode streaming --exp-dir "$exp_dir" --epoch "$e" \
        --avg "$(const "C.l3_avg($e)")" --use-averaged-model 1 "${EVAL_STREAM[@]}" \
        --level EVAL --name "$id-e$e" --summary-file "$run_dir/summary-e$e.txt" \
        "${EVAL_FLAGS[@]}" "${SKIP[@]}" || rc=$?
      if [ $dry -eq 0 ] && [ -f "$run_dir/summary-e$e.txt" ]; then
        cat "$run_dir/summary-e$e.txt" >> "$run_dir/summary.txt.tmp"
      fi
    done
    if [ $dry -eq 0 ]; then mv "$run_dir/summary.txt.tmp" "$run_dir/summary.txt"; fi
    exit $rc
    ;;

  NOOP)
    run sleep "$(jf params.seconds)"
    if [ $dry -eq 0 ]; then printf -- "---\nname: %s\ndev_wer: 0.00\ngates: skipped\n" "$id" > "$run_dir/summary.txt"; fi
    exit "$(jf params.exit_code)"
    ;;

  *)
    echo "unknown kind $kind" >&2
    exit 2
    ;;
esac
