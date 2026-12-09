#!/usr/bin/env bash
# Data for egs/vi/audiotok_125 is shared with the 25 Hz reference recipe.
#
# If ../ASR/data exists, link it as ./data (the token rate does not affect
# data prep). Otherwise run ../ASR/prepare.sh with the same flags and link the
# result. The root .gitignore ignores `data`, so a fresh clone needs this step.
#
#   bash prepare.sh                         # link only
#   bash prepare.sh --train-s1 ... --test-s1 ...   # full prep in ../ASR, then link

set -euo pipefail

DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ASR_DIR=$(cd "$DIR/../ASR" && pwd)

if [ ! -d "$ASR_DIR/data/fbank" ]; then
  echo "$ASR_DIR/data/fbank missing, running ../ASR/prepare.sh $*"
  (cd "$ASR_DIR" && bash prepare.sh "$@")
fi

for name in data local; do
  if [ ! -e "$DIR/$name" ]; then
    ln -s "../ASR/$name" "$DIR/$name"
    echo "linked $DIR/$name -> ../ASR/$name"
  fi
done
if [ ! -e "$DIR/shared" ]; then
  ln -s ../../../icefall/shared "$DIR/shared"
fi

for f in data/lang_bpe_2000/bpe.model data/fbank/vi_cuts_test_s1.jsonl.gz \
         data/fbank/vi_cuts_train_s1.jsonl.gz data/fbank/vi_cuts_train_s2.jsonl.gz \
         data/fbank/vi_cuts_train_s3.jsonl.gz data/fbank/vi_cuts_train_s4.jsonl.gz; do
  if [ ! -s "$DIR/$f" ]; then
    echo "missing $DIR/$f" >&2
    exit 1
  fi
done
echo "data ready: $(readlink -f "$DIR/data")"
