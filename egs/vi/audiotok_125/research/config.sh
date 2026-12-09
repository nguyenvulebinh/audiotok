# Experiment config, sourced by research/run_experiment.sh and research/wake.sh.
#
# EXTRA_FLAGS: the current best tokenizer flags. The agent updates it when a
# candidate with different flags is kept. B0 (the baseline) is:
#   --tokenizer-downsample 2 --tokenizer-downsample-kernel 2 --tokenizer-left-context 64
#   --tokenizer-num-layers 2 --tokenizer-heads 8 --fsq-levels 8,5,5,5
# (L1 learning rate: train.py default --base-lr 0.045. A --base-lr in a job's
# --extra applies to L1 only; run_job.sh strips it for L2/L3, which use their
# own full fine-tune rates.)
# --fsq-levels must keep prod(levels) <= 1024 (125 bit/s at 12.5 Hz);
# --tokenizer-downsample stays 2.
#
# GPU: only for manual run_experiment.sh runs. The campaign scheduler uses
# prepare_research.GPUS (2-7).
# AGENT_MODEL: model for the headless cursor-agent ticks ("" = CLI default).

GPU=1
AGENT_MODEL=""

EXTRA_FLAGS="--tokenizer-downsample 2 \
--tokenizer-downsample-kernel 2 \
--tokenizer-left-context 64 \
--tokenizer-num-layers 2 \
--tokenizer-heads 8 \
--fsq-levels 8,5,5,5"
