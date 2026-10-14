#!/usr/bin/env bash
# Prepare Vietnamese data for egs/vi/ASR/audiotok.
#
# Produces:
#   data/lang_bpe_2000/bpe.model   gipformer1.5 SentencePiece (vocab 2000, uppercase)
#   data/lang_bpe_2000/tokens.txt
#   data/manifests/vi_{recordings,supervisions}_{train_s1,train_s2,train_s3,train_s4,test_s1}.jsonl.gz
#   data/fbank/vi_cuts_{train_s1,train_s2,train_s3,train_s4,test_s1}.jsonl.gz
#
# Transcripts: strip "language Vietnamese<asr_text>" and uppercase, so they
# match the gipformer1.5 BPE. test_s1 is the dev/test set.
#
# Run from egs/vi/ASR. Each flag is a NeMo JSONL path:
#   bash prepare.sh \
#     --train-s1 /path/to/train_s1.jsonl \
#     --train-s2 /path/to/train_s2.jsonl \
#     --train-s3 /path/to/train_s3.jsonl \
#     --train-s4 /path/to/train_s4.jsonl \
#     --test-s1 /path/to/test_s1.jsonl

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

set -eou pipefail

stage=0
stop_stage=2
train_s1=
train_s2=
train_s3=
train_s4=
test_s1=
num_jobs=16

. shared/parse_options.sh || exit 1

if [ -z "$train_s1" ] || [ -z "$train_s2" ] || [ -z "$train_s3" ] || \
   [ -z "$train_s4" ] || [ -z "$test_s1" ]; then
  echo "$0: set --train-s1 --train-s2 --train-s3 --train-s4 --test-s1" >&2
  exit 1
fi

mkdir -p data/lang_bpe_2000 data/manifests data/fbank

log() {
  echo "$(date '+%Y-%m-%d %H:%M:%S') $*"
}

if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
  log "Stage 0: copy gipformer1.5 bpe.model and tokens.txt (vocab 2000)"
  lang=data/lang_bpe_2000
  if [ ! -s $lang/bpe.model ] || [ ! -s $lang/tokens.txt ]; then
    curl -fsSL -o $lang/bpe.model \
      https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt/resolve/main/bpe.model
    curl -fsSL -o $lang/tokens.txt \
      https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt/resolve/main/tokens.txt
  fi
  log "bpe.model: $(wc -c < $lang/bpe.model) bytes, tokens: $(wc -l < $lang/tokens.txt) lines"
fi

if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
  log "Stage 1: JSONL -> Lhotse manifests (strip prefix, uppercase, drop unrepresentable)"
  python3 local/prepare_manifests.py \
    --output-dir data/manifests \
    --bpe-model data/lang_bpe_2000/bpe.model \
    --num-jobs "$num_jobs" \
    --source "vi:train_s1=$train_s1" \
    --source "vi:train_s2=$train_s2" \
    --source "vi:train_s3=$train_s3" \
    --source "vi:train_s4=$train_s4" \
    --source "vi:test_s1=$test_s1"
fi

if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
  log "Stage 2: fbank (80-dim). Train splits (train_s1 train_s2 train_s3 train_s4) are speed-perturbed."
  python3 local/compute_fbank.py \
    --bpe-model data/lang_bpe_2000/bpe.model \
    --train-splits train_s1 train_s2 train_s3 train_s4
fi

log "Done. Train with: python3 audiotok/train.py --bpe-model data/lang_bpe_2000/bpe.model"
