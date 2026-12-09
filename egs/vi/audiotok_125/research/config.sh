# Agent-editable experiment config, sourced by research/run_experiment.sh.
#
# GPU: set by the human at setup. Never use any other GPU.
# EXTRA_FLAGS: tokenizer / optimizer flags appended to the fixed proxy flags in
# research/prepare_research.py (PROXY_TRAIN_FLAGS) and passed unchanged to
# research/evaluate.py. --fsq-levels must keep prod(levels) <= 1024 (125 bit/s
# at 12.5 Hz); --tokenizer-downsample stays 2.
#
# The values below are B0, the baseline of the autoresearch loop.

GPU=1

EXTRA_FLAGS="--tokenizer-downsample 2 \
--tokenizer-downsample-kernel 2 \
--tokenizer-left-context 64 \
--tokenizer-num-layers 2 \
--tokenizer-heads 8 \
--fsq-levels 8,5,5,5 \
--base-lr 0.045"
