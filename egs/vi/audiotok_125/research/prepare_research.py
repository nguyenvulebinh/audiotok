#!/usr/bin/env python3
"""Fixed constants and the dev set for the audiotok_125 autoresearch campaign.

READ-ONLY for the research agent once "freeze constants" is committed at the
end of phase P0. During P0 the agent fills in the values marked TBD (see
research/program.md, phase P0).

Run from egs/vi/audiotok_125:
    python3 research/prepare_research.py          # writes research/data/dev.jsonl.gz
    python3 research/prepare_research.py --show   # prints the constants
"""

import argparse
import os
from pathlib import Path

RECIPE_DIR = Path(__file__).resolve().parent.parent
RESEARCH_DIR = RECIPE_DIR / "research"

# ---------------------------------------------------------------- objective
# Gate on the nominal rate 25 Hz / tokenizer downsample. The measured
# tokens / second is reported too; it is ~1-2% lower on short utterances
# because of the encoder_embed edge frames, not because of the tokenizer.
TOKEN_RATE_HZ = 12.5
TOKEN_RATE_TOL_HZ = 0.2
# Half-bitrate framing (agreed): 12.5 Hz * log2(codebook) <= 125 bit/s,
# i.e. prod(--fsq-levels) <= 1024.
BITRATE_CAP_BPS = 125.0
# Final success: promoted 12.5 Hz model (stage1.sh -> stage2.sh -> stage3.sh) reaches
# streaming WER <= TARGET25_WER + TOL_WER.
TOL_WER = 1.0  # TBD: human decides

# ------------------------------------------------------------- proxy budget
PROXY_BATCHES = 3000  # TBD: calibrated by next agent (baseline trains ~30 min)
PROXY_MAX_DURATION = 600
PROXY_TIMEOUT_MIN = 90  # TBD: calibrated by next agent (2.5 x baseline total minutes)
PROXY_SEED = 42
# The loop must not start while this is None.
# max(0.15, 2 * std(B0 dev_wer over seeds 42, 43, 44)), absolute WER points.
NOISE_MARGIN_WER = None  # TBD: calibrated by next agent

# Stage-1 style proxy: frozen gipformer, non-causal, tokenizer-only training.
INIT_CKPT = os.path.expanduser("~/.cache/gipformer_ckpt/model.pt")
PROXY_TRAIN_FLAGS = [
    "--world-size", "1",
    "--num-epochs", "100",
    "--start-epoch", "1",
    "--use-audio-tokenizer", "1",
    "--use-bf16", "1",
    "--causal", "0",
    "--freeze-pretrained", "1",
    "--bpe-model", "data/lang_bpe_2000/bpe.model",
    "--max-duration", str(PROXY_MAX_DURATION),
    "--init-ckpt", INIT_CKPT,
    "--tensorboard", "0",
    "--save-every-n", "1000000",
]

# ------------------------------------------------------------- campaign
# GPUs the scheduler may use. It never touches any other GPU.
GPUS = [2, 3, 4, 5, 6, 7]
# Other users' jobs (e.g. vLLM servers) come and go on these GPUs. A job starts
# on a GPU only if nvidia-smi shows at least GPU_MEM_NEED_GB[kind] +
# GPU_MEM_MARGIN_GB free there (one campaign job per GPU). P0 may adjust the
# needs from the measured peak_vram_mb (peak + ~20%).
GPU_MEM_NEED_GB = {"L1": 12, "L2": 20, "L3": 25, "EVAL": 4, "NOOP": 0}
GPU_MEM_MARGIN_GB = 2
# A job that dies of CUDA OOM (or without an exit code) is requeued automatically
# up to this many times; the GPU it died on is skipped for GPU_COOLDOWN_MIN.
MAX_OOM_RETRIES = 3
GPU_COOLDOWN_MIN = 10
CAMPAIGN_HOURS = 96
# (name, start hour, end hour) relative to the campaign start in state/START.
PHASES = [
    ("P0", 0, 3),     # calibration
    ("P1", 3, 26),    # L1 search, group A (+ L2 confirmations)
    ("P2", 26, 40),   # L2 search, group C + Stage-2 ablation
    ("P3", 40, 94),   # L3 shortened full chains
    ("WRAP", 94, 96),  # REPORT.md, no new submissions
]

# ------------------------------------------------------------- level 2
# Short causal proxy: init from an L1 proxy-final.pt, nothing frozen, causal.
L2_BATCHES = 3000  # TBD: calibrated in P0 (L2 trains ~45 min)
L2_S2_BATCHES = 1500  # TBD: non-causal full fine-tune batches for l2_mode=s1s2s3
L2_MAX_DURATION = 600
L2_TIMEOUT_MIN = 120  # TBD: calibrated in P0 (2.5 x B0-L2 total minutes)
L2_CHUNK_SIZE = "16,32,64,-1"
L2_LEFT_CONTEXT_FRAMES = "64,128,256,-1"
L2_NOISE_MARGIN = None  # TBD: max(0.2, 2 * std(B0-L2 dev_wer over 2 seeds)) in P0
B0_L2_WER = None  # TBD: mean of the B0-L2 seeds in P0
L2_TRAIN_FLAGS = [
    "--world-size", "1",
    "--num-epochs", "100",
    "--start-epoch", "1",
    "--use-audio-tokenizer", "1",
    "--use-bf16", "1",
    "--bpe-model", "data/lang_bpe_2000/bpe.model",
    "--max-duration", str(L2_MAX_DURATION),
    "--tensorboard", "0",
    "--save-every-n", "1000000",
    "--lr-batches", "15000",
    "--lr-epochs", "6",
]
# L2 learning rate (job param base_lr, submit.py --l2-lr); same as stage2/3.sh.
L2_BASE_LR = 0.0045

# Streaming evaluation setting shared by L2, L3 and TARGET25.
EVAL_CHUNK_SIZE = 32
EVAL_LEFT_CONTEXT_FRAMES = 256

# ------------------------------------------------------------- level 3
# Shortened full chain stage1.sh -> stage2.sh -> stage3.sh on L3_GPUS GPUs.
L3_GPUS = 3
L3_S1_EPOCHS = 3
L3_S2_EPOCHS = 2  # 0 skips Stage 2 (if the P2 ablation says it is not needed)
L3_S3_EPOCHS = 8
L3_EVAL_EPOCHS = [4, 6, 8]
L3_TIMEOUT_HOURS = 60
# TARGET25 at matched Stage-3 epochs: ../ASR/audiotok/exp_stage2 evaluated in
# streaming mode with avg = min(3, epoch - 1), averaged model.
TARGET25_CURVE = {}  # TBD: filled in P0, e.g. {4: x, 6: y, 8: z, 10: w, 20: v}

EVAL_TIMEOUT_MIN = 60

# --------------------------------------------------------------- reference
# Measured with research/evaluate.py on the full dev set (greedy).
CEILING_WER = 4.31  # gipformer model.pt, no tokenizer, offline (measured 2026-12-09)
TARGET25_WER = 7.82  # ../ASR/audiotok/exp_stage2 (25 Hz causal stage = our stage 3) epoch 20 avg 5 (averaged model), streaming chunk 32 / left 256 (measured 2026-12-09)
R25_PROXY_WER = None  # TBD: next agent (proxy recipe with --tokenizer-downsample 1)
B0_WER = None  # TBD: next agent (median of 3 seeds of the default config)

TARGET25 = dict(
    exp_dir=str(RECIPE_DIR.parent / "ASR" / "audiotok" / "exp_stage2"),
    epoch=20,
    avg=5,
    use_averaged_model=1,
    chunk_size=32,
    left_context_frames=256,
    tokenizer_downsample=1,
)

# --------------------------------------------------------------- dev set
SOURCE_DEV_CUTS = RECIPE_DIR / "data" / "fbank" / "vi_cuts_test_s1.jsonl.gz"
DEV_CUTS = RESEARCH_DIR / "data" / "dev.jsonl.gz"
DEV_NUM_UTTS = 760


def bitrate_bps(codebook_size: int, token_rate_hz: float = TOKEN_RATE_HZ) -> float:
    import math

    return token_rate_hz * math.log2(codebook_size)


def l3_avg(epoch: int) -> int:
    return max(1, min(3, epoch - 1))


def show() -> None:
    for k, v in sorted(globals().items()):
        if k.isupper():
            print(f"{k} = {v!r}")


def prepare_dev() -> None:
    from lhotse import load_manifest_lazy

    DEV_CUTS.parent.mkdir(parents=True, exist_ok=True)
    cuts = load_manifest_lazy(SOURCE_DEV_CUTS).to_eager()
    n = 0
    dur = 0.0
    for c in cuts:
        assert c.has_features, f"{c.id} has no features"
        n += 1
        dur += c.duration
    if n != DEV_NUM_UTTS:
        raise SystemExit(f"dev set has {n} cuts, expected {DEV_NUM_UTTS}")
    cuts.to_file(DEV_CUTS)
    print(f"wrote {DEV_CUTS}: {n} cuts, {dur / 3600:.2f} h")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.show:
        show()
        return
    prepare_dev()


if __name__ == "__main__":
    main()
