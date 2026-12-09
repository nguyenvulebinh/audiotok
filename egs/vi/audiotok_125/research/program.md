# audiotok_125 autoresearch

Goal: make the 12.5 Hz discrete audio tokens (<= 125 bit/s) as informative as
possible for Vietnamese ASR. The tokens are the product; the gipformer
Zipformer/decoder/joiner are a frozen training vehicle.

Two levels of targets:
- In this loop: beat B0 (default 12.5 Hz config, proxy recipe) on dev_wer
  from research/evaluate.py --mode offline (lower is better). Progress is
  gap_closed = (B0 - best) / (B0 - R25-proxy). CEILING (gipformer, no
  tokenizer) is the absolute bound.
- Final (outside this loop, human-gated): promoted configs trained with the full
  stage1.sh -> stage2.sh -> stage3.sh pipeline (frozen non-causal -> full
  fine-tune non-causal -> full fine-tune causal) must reach streaming WER <=
  TARGET25 + TOL_WER, where TARGET25 = ../ASR/audiotok/exp_stage2 epoch 20 avg 5
  (25 Hz, 250 bit/s; the 25 Hz recipe's causal stage, our stage 3). Do not
  compare proxy numbers with TARGET25 directly.

All commands run from icefall/egs/vi/audiotok_125 with:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate audiotok
    export PYTHONPATH=$(cd ../../.. && pwd):$PWD/audiotok

## Setup (with the human)
0. Read research/HANDOFF.md first (current status, TBD constants, verified
   commands). Run `CUDA_VISIBLE_DEVICES=1 python3 research/smoke_test.py` to
   confirm the codebase still works before using any GPU time.
1. Agree on a run tag, e.g. `dec10`. Branch `autoresearch/<tag>` (or
   `autoresearch/<tag>-gpu<N>`) must not exist. Create it from the current
   icefall HEAD inside icefall/.
2. Read for context: README.md, research/program.md,
   research/prepare_research.py, research/evaluate.py,
   research/run_experiment.sh, audiotok/audio_tokenizer.py, and the tokenizer
   parts of audiotok/train.py (add_model_arguments, get_audio_tokenizer_model,
   apply_freeze_pretrained, proxy_budget_reached).
3. Verify: `bash prepare.sh` passes (data linked), ~/.cache/gipformer_ckpt/model.pt
   exists, research/data/dev.jsonl.gz exists (else `python3
   research/prepare_research.py`). config.sh defaults to GPU=1; check
   `nvidia-smi -i 1` shows >= 20 GB free. If not, ask the human which GPU to
   use and write it into config.sh. Never use any other GPU.
4. `bash research/run_experiment.sh --dry-run` prints the commands and passes.
5. Calibrate (once):
   a. Run B0 with `bash research/run_experiment.sh --run-id b0-s42` and adjust
      PROXY_BATCHES so a run trains in ~30 min (train_seconds in the summary;
      use `--batches N --run-id calib-N` for shorter probes).
   b. With that PROXY_BATCHES: `--run-id b0-s43 --seed 43`, `--run-id b0-s44
      --seed 44`, and R25-proxy: `--run-id r25-proxy --extra
      "--tokenizer-downsample 1 --tokenizer-left-context 128"` (its gates fail
      by design: 250 bit/s at 25 Hz; it is a reference).
   c. Record in research/prepare_research.py: PROXY_BATCHES, PROXY_TIMEOUT_MIN
      (2.5 x the B0 total minutes), NOISE_MARGIN_WER = max(0.15, 2 * std of the
      3 B0 seeds), B0_WER (median), R25_PROXY_WER. Commit "freeze proxy
      constants". After this commit prepare_research.py, evaluate.py,
      run_experiment.sh and smoke_test.py are read-only.
6. research/results.tsv already holds CEILING, TARGET25 and init125 (status
   reference). Append R25-proxy (reference) and B0 (median of the 3 seeds,
   status keep); B0 is the best-so-far that the loop starts from.
7. Confirm with the human, then start the loop.

## Rules
CAN: edit audiotok/audio_tokenizer.py and research/config.sh only.
CANNOT: edit prepare_research.py, evaluate.py, run_experiment.sh,
smoke_test.py, train.py, model.py, zipformer.py, data/, BPE, or the gipformer
checkpoint; install packages; change the dev set; raise the bitrate cap; add
right context or any look-ahead (tokenizer-right-context stays 0, downsampler
stays causal); change the token rate (--tokenizer-downsample stays 2).
Keep the public contract of AudioTokenizerBottleneck: constructor arguments
used by train.py, forward(x, x_lens) -> (embeds at encoder rate, indexes at
token rate), streaming_forward, get_init_state, token_lens, codebook_size, and
the module-level state helpers.
Must keep passing: verify_tokens.py --mode correctness (offline/streaming
parity, stack/unstack, batched==single) for the shipped config. evaluate.py
runs it as a gate.
VRAM is soft: one A6000 shared; stay below ~40 GB peak.
Simplicity criterion: a change within NOISE_MARGIN_WER of best is kept only
if it simplifies code or lowers params/compute; deleting code at equal WER is
a win; a tiny gain that adds lots of complexity is not worth it.

## Output and logging
Run: `bash research/run_experiment.sh > /dev/null 2>&1` (all output goes to
research/runs/<commit>/run.log; never tee or cat it whole).
Read: `grep -E "^(dev_wer|gap_closed|bitrate_bps|perplexity|utilization|peak_vram_mb|gates):" research/runs/<commit>/run.log`
Empty output = crash: `tail -n 60 research/runs/<commit>/run.log`.

results.tsv (tab-separated, untracked):
commit	dev_wer	gap_closed	bitrate_bps	perplexity	memory_gb	status	description
status is one of keep | discard | crash | invalid | reference. Crashes get dev_wer 0.00.
A run whose `gates:` line is not `pass` is `invalid` (treated as discard).

## Loop (never stop)
1. Check git state (branch, HEAD = current best).
2. Pick one idea and implement it as a minimal diff to the editable files.
3. git commit -m "<idea>".
4. Run the experiment (redirected). run_experiment.sh kills it at PROXY_TIMEOUT_MIN.
5. Read the summary. Record the row in results.tsv.
6. Keep if gates pass and dev_wer < best_dev_wer - NOISE_MARGIN_WER, or within the
   margin with a simplicity win. Otherwise `git reset --hard HEAD~1`.
7. Every 5 kept commits: rerun the current best with `--seed 43`. If it is no
   longer better than the previous best by the margin, revert it (it was noise).
8. Every 10 experiments: append 3-5 lines to research/notes.md (untracked):
   what worked, what failed, the next hypotheses. Read it before choosing ideas.
Crashes: fix trivial bugs (typos, shapes) and rerun; after 3 failed attempts
log `crash` and move on. Never ask the human whether to continue; run until
interrupted. If out of ideas, re-read notes.md and the code, combine near-misses,
or try a more radical idea from the backlog.

## Idea backlog (start at the top; one change per experiment)
Capacity before the quantizer matters most; the upsampler cannot add token info.
1. Downsampler: kernel 2 vs 4 (--tokenizer-downsample-kernel); init (mean vs
   learned); add LayerNorm before the downsampler.
2. FSQ layout at <= 1024 codes: 8,5,5,5 | 4,4,4,4,4 | 8,8,4,4 | 7,7,7,3 |
   8,8,16. Also the FSQ eps and the in-projection init scale.
3. Pre-quantizer capacity at 12.5 Hz: 1-2 small causal conformer/LConv layers
   between the downsampler and the quantizer (left context only).
4. Post-quantizer conformer depth 0/1/2/4 and left context 32/64/128 (12.5 Hz
   frames). A deep decoder can hide weak codes: if dev_wer only holds up
   with depth, the codes themselves are weak. Prefer shallower at equal WER.
5. Optimization: --base-lr for the tokenizer (0.02/0.045/0.08), quant-skip
   schedule (start 0.5 -> 0 over 2000 batches), stop-gradient on/off (no effect
   while frozen; skip until promoted).
6. Codebook health: entropy/utilization regularizer on soft FSQ codes, or
   dither during training; keep only if dev_wer improves.
7. Upsampler: plain repeat vs per-phase Linear (simplification check).

## Promotion (human-gated, outside the loop)
When the best proxy config beats B0 by >= 3x NOISE_MARGIN_WER, or once a day,
write research/promote.md with the top 2-3 distinct configs (commit and
EXTRA_FLAGS) plus B0 as the control. The human runs stage1.sh -> stage2.sh ->
stage3.sh for each with the default (TARGET25-equal) budget, then
`python3 research/evaluate.py --mode streaming --exp-dir audiotok/exp_stage3
--epoch 20 --avg 5 --use-averaged-model 1 --causal 1 --chunk-size 32
--left-context-frames 256 <EXTRA_FLAGS>`. Results go into notes.md as a
table: TARGET25, B0-full and each promoted config. Success = a promoted config
with streaming WER <= TARGET25 + TOL_WER at <= 125 bit/s. The proxy is
Stage-1/non-causal/frozen, so only these full runs count as conclusions.
