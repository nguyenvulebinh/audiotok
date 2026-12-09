#!/usr/bin/env python3
"""Fixed constants and the dev set for the audiotok_125 autoresearch loop.

READ-ONLY for the research agent once "freeze proxy constants" is committed.
Only the human (or the next agent during the one-time calibration in
research/program.md) may change values marked TBD.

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
