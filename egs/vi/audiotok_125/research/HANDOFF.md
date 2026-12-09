# HANDOFF: audiotok_125 (written 2026-12-09)

Read this first, then [`program.md`](program.md). Nothing has been trained yet.
The codebase is verified end to end without training; the next agent's first
GPU job is the one-time calibration (Setup step 5 in program.md).

## Status

Built `icefall/egs/vi/audiotok_125`, a self-contained 12.5 Hz copy of the
25 Hz recipe in `../ASR` (which is byte-for-byte unchanged:
`git diff -- egs/vi/ASR` is empty). See the README "What differs from ../ASR"
section for the file-by-file summary. In short:

- `audiotok/audio_tokenizer.py`: causal stride-2 `TokenDownsample` (kernel 2 =
  concat + Linear, kernel 4 = Conv1d with a streaming `down_cache`),
  `TokenUpsample` (repeat + zero-init per-phase Linear), `token_lens`, generic
  state helpers, FSQ levels rounded.
- `audiotok/train.py`: `--tokenizer-downsample 2`, `--tokenizer-downsample-kernel 2`,
  `--tokenizer-left-context 64`, chunk-size validation, `--max-train-batches` /
  `--max-train-minutes` (writes `proxy-final.pt` with train_loss, loss_finite,
  train_seconds, peak_vram_mb, then exits).
- Token consumers (`extract_tokens.py`, `verify_tokens.py`, `export.py`,
  `export-onnx-streaming.py`) use token lengths and the optional `down_cache`.
- `research/`: `prepare_research.py` (constants, dev set), `evaluate.py`
  (metric + gates), `run_experiment.sh`, `config.sh` (B0), `smoke_test.py`,
  `program.md`, this file.
- Training is three scripts sharing `common.sh`: `stage1.sh` (frozen gipformer,
  tokenizer only, non-causal) -> `stage2.sh` (full fine-tune, non-causal) ->
  `stage3.sh` (full fine-tune, causal, the target; `--from-scratch 1` for random
  init). `--dry-run 1` prints the train.py command. In `../ASR` the same
  stages are named stage1 / stage1a / stage2.

## Bugs found and fixed on the way (relevant to ../ASR results too)

1. **FSQ levels drift under checkpoint averaging.** `average_checkpoints_with_averaged_model`
   turns `_levels = [8, 5, 5, 5]` into `[7.999999, 5.0000038, ...]`; FSQ's
   `levels % 2 == 1` test then treats the 5-level dims as even and shifts the
   grid. On 20 dev utts the 25 Hz exp_stage2 (avg 5) went from 33.5% to 10.3%
   WER once fixed. `../ASR/audiotok/streaming_decode.py --use-averaged-model 1`
   (and decode.py with averaging) still has this bug; `../ASR` was left
   untouched on purpose. Fixed here by rounding levels in `_FSQ.forward` and in
   `evaluate.py` by restoring the FSQ buffers from the last checkpoint.
2. `kaldifeat` is not installed in the `audiotok` env, and `streaming_decode.py`
   / `extract_tokens.py` imported it at module level. Now imported lazily (only
   needed for on-the-fly fbank of cuts without features).
3. ONNX export needs opset 14 (the tokenizer attention uses
   `scaled_dot_product_attention`); `export-onnx-streaming.py` takes `--tokens`,
   not `--bpe-model` as the old ../ASR README says.
4. gipformer `model.pt` ships a `ctc_output.*` head the transducer model does not
   use; loaders tolerate exactly those unexpected keys.
5. **Causal warm start dropped all depthwise convs.** The causal Zipformer uses
   `ChunkCausalDepthwiseConv1d` (`causal_conv`, `chunkwise_conv`,
   `chunkwise_conv_scale`) while the non-causal one has a plain
   `depthwise_conv`. With `--init-ckpt ... strict=False`, every causal stage that
   starts from a non-causal checkpoint left 32 convs randomly initialized (the
   25 Hz `../ASR` stage2 log shows 160 missing / 64 unexpected keys; that is how
   TARGET25 was trained). `train.py` now maps them (`map_noncausal_depthwise`:
   chunkwise_conv = full kernel, causal parts = 0; exact with full context,
   verified max |diff| = 0.0). This matters a lot for the short L2 proxy; in L3
   it is applied to both the best config and B0-full, but it gives our L3 an
   early-epoch advantage over the TARGET25_CURVE (keep that in mind).

## Verified commands and outputs (no training, GPU 1 only)

Environment for every command (from `icefall/egs/vi/audiotok_125`):

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate audiotok
export PYTHONPATH=$(cd ../../.. && pwd):$PWD/audiotok
```

- `python3 audiotok/verify_tokens.py --mode correctness --device cpu` (also with
  `--tokenizer-downsample-kernel 4`, and with `--tokenizer-num-layers 0
  --fsq-levels 4,4,4,4,4`): all of `ds1`, `ds2-k2`, `ds2-k4`, `cli(...)` pass
  (range, determinism, shapes, batched offline == single with odd lengths,
  offline/streaming parity, stack/unstack, batched == single streaming).
- `CUDA_VISIBLE_DEVICES=1 python3 research/smoke_test.py`:
  ```
  smoke[ds2-k2]: ok  missing_keys=76 (all audio_tokenizer.*) unexpected=2 (ctc_output.* only)  T25=348 tokens=174  loss/frame=9.008  grads_nonzero=74/74  params: model=81.77M tokenizer=13.15M (down=0.525M up=0.525M)
  smoke[ds2-k4]: ok  missing_keys=76 (all audio_tokenizer.*) unexpected=2 (ctc_output.* only)  T25=348 tokens=174  loss/frame=13.121  grads_nonzero=74/74  params: model=82.30M tokenizer=13.67M (down=1.049M up=0.525M)
  ```
  (one 3-cut batch, forward + backward, no optimizer step; encoder_out_lens
  unchanged; gradients only in audio_tokenizer.*)
- `bash research/run_experiment.sh --dry-run`: `dry-run: all paths exist`.
- `train.py` budget helpers (`proxy_budget_reached`, `save_proxy_final`) unit-tested
  on CPU. The full proxy training path itself has NOT been run (no training in
  this task); the first calibration run exercises it.
- `extract_tokens.py` (gipformer + untrained tokenizer, causal, chunk 32, kernel 2
  and 4, 3 utts): 63 / 62 / 29 tokens for 5.06 / 5.00 / 2.38 s = 12.2-12.5 tok/s.
- `export-onnx-streaming.py` (kernel 4, CPU) exports; onnxruntime runs 2 chunks:
  `encoder_out (1, 16, 512)`, `audio_tokens (1, 8)`, state `cached_tok_down (1, 512, 2)`,
  metadata `tokenizer_downsample=2 audio_token_rate=12.5 audio_token_shift_ms=80`.
- `research/results.tsv` (untracked) holds the reference rows; full summaries in
  `research/runs/reference/*.txt`:

  | id | dev_wer | bit/s | perplexity | how |
  |---|---|---|---|---|
  | CEILING | 4.31 | n/a | n/a | `evaluate.py --checkpoint ~/.cache/gipformer_ckpt/model.pt --no-tokenizer 1 --skip-gates 1` |
  | TARGET25 | 7.82 | 249.1 | 436.9 | `evaluate.py --mode streaming --exp-dir ../ASR/audiotok/exp_stage2 --epoch 20 --avg 5 --use-averaged-model 1 --tokenizer-downsample 1 --tokenizer-left-context 128 --causal 1 --chunk-size 32 --left-context-frames 256 --skip-gates 1` |
  | init125 | 233.72 | 124.6 | 1.0 | `evaluate.py --checkpoint ~/.cache/gipformer_ckpt/model.pt` (untrained tokenizer collapses to one code; pipeline check only, gates pass) |

  `CEILING_WER` and `TARGET25_WER` are written into `prepare_research.py`.
  Each full-dev evaluation takes 10-35 s on GPU 1 and < 1.3 GB.

## Baseline starting point

- `research/config.sh` is exactly B0: `--tokenizer-downsample 2
  --tokenizer-downsample-kernel 2 --tokenizer-left-context 64
  --tokenizer-num-layers 2 --tokenizer-heads 8 --fsq-levels 8,5,5,5`
  (L1 uses train.py's default `--base-lr 0.045`; `--base-lr` is kept out of
  EXTRA_FLAGS so it cannot override the L2/L3 full fine-tune rate 0.0045).
- Proxy recipe (`PROXY_TRAIN_FLAGS`): Stage-1 style, `--freeze-pretrained 1
  --causal 0 --world-size 1 --use-bf16 1 --max-duration 600`, init gipformer
  `model.pt`, seed 42, stop after `PROXY_BATCHES`.
- Targets (agreed): the loop beats B0 on proxy dev_wer at <= 125 bit/s; the
  final full-pipeline 12.5 Hz model must reach streaming WER <= TARGET25 (7.82)
  + TOL_WER. Never compare proxy numbers with TARGET25 directly.

## Autonomous campaign (4 days, GPUs 2-7)

The research loop runs without a human: an always-on scheduler keeps GPUs 2-7
busy, and cron wakes a headless cursor-agent every 20 min to record results,
apply the keep/discard rules and queue the next experiments. Everything the
agent needs is in [`program.md`](program.md).

- Start (the only human step, when GPUs 2-7 are free):
  `bash research/start_campaign.sh [--tag dec10]`. It checks prerequisites,
  creates branch `autoresearch/<tag>`, writes `research/state/START`
  (deadline = start + 96 h), installs the cron line and runs the first wake.
- Watch: `python3 research/status.py`, `research/state/STATE.md`,
  `research/state/JOURNAL.md`, `research/results.tsv`,
  `research/state/agent_logs/`, `research/state/scheduler.log`,
  `research/state/BLOCKED.md` (only if something is stuck), and
  `research/REPORT.md` at the end.
- Stop: `bash research/stop_campaign.sh` (no new jobs or ticks; running jobs
  finish). Resume: `rm research/state/STOP && bash research/install_cron.sh`.
- Phases: P0 calibration (0-3 h) -> P1 L1 search (3-26 h) -> P2 L2 search and
  Stage-2 ablation (26-40 h) -> P3 shortened L3 chains, best vs B0 (40-94 h)
  -> WRAP report (94-96 h).
- Pieces: `submit.py` (queue a job), `scheduler.py` (GPU pool, priorities,
  timeouts), `run_job.sh` (L1 / L2 / L3 / EVAL / NOOP on a git snapshot of the
  job's commit), `record.py` (results.tsv row), `status.py` (digest and
  wake decision), `wake.sh` (cron target), `campaign.py` (shared helpers),
  `templates/STATE.md`.

## Open items (TBD, filled by the agent in P0)

- `PROXY_BATCHES`, `PROXY_TIMEOUT_MIN`, `NOISE_MARGIN_WER`, `B0_WER`,
  `R25_PROXY_WER`, `L2_BATCHES`, `L2_S2_BATCHES`, `L2_TIMEOUT_MIN`,
  `L2_NOISE_MARGIN`, `B0_L2_WER`, `TARGET25_CURVE`, possibly `L3_S3_EPOCHS`.
- `TOL_WER` (placeholder 1.0): the human confirms; it is only used after the
  campaign.
- GPUs 2-7 were fully used by other jobs (~45 GB each) when this was written;
  the scheduler starts a job only where its memory need (GPU_MEM_NEED_GB per
  kind + 2 GB) is free, backfills around other users' jobs, and requeues jobs
  that die of CUDA OOM (up to 3 times, 10 min cooldown on that GPU).
- Another user (`fretkow…`) runs vLLM servers (2 x TP=2, 26.8 GB per GPU) that
  move between GPUs 2-7. With 22 GB left, L1 and EVAL jobs fit next to them;
  L2/L3 wait for a clean GPU unless P0 lowers their memory need.
- Every script pins the `audiotok` env through `research/env.sh` (the env's
  bin/ first on PATH; fails loudly if torch/k2/lhotse/kaldialign are missing).
  The first start failed because wake.sh put /usr/bin first and `conda
  activate` was a no-op, so jobs ran on the system Python.

## Known limits

- The proxy is Stage-1, non-causal and frozen; only promoted full stage1.sh ->
  stage2.sh -> stage3.sh runs (with B0 as control) count as conclusions.
- GPUs are shared with other users' jobs; the batch budget (not wall clock) keeps
  runs comparable, the timeout catches stalls.
- The bitrate cap is 125 bit/s (half-bitrate framing, agreed).
- Evaluation uses precomputed fbank for both offline and streaming modes, so
  TARGET25 here can differ slightly from `streaming_decode.py`, which computes
  fbank on the fly with kaldifeat.
