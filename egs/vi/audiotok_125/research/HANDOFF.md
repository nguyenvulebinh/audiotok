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
  --tokenizer-num-layers 2 --tokenizer-heads 8 --fsq-levels 8,5,5,5
  --base-lr 0.045`, `GPU=1`.
- Proxy recipe (`PROXY_TRAIN_FLAGS`): Stage-1 style, `--freeze-pretrained 1
  --causal 0 --world-size 1 --use-bf16 1 --max-duration 600`, init gipformer
  `model.pt`, seed 42, stop after `PROXY_BATCHES`.
- Targets (agreed): the loop beats B0 on proxy dev_wer at <= 125 bit/s; the
  final full-pipeline 12.5 Hz model must reach streaming WER <= TARGET25 (7.82)
  + TOL_WER. Never compare proxy numbers with TARGET25 directly.

## Open items (TBD)

- `PROXY_BATCHES` (placeholder 3000) and `PROXY_TIMEOUT_MIN` (placeholder 90):
  calibrate so a B0 run trains ~30 min.
- `NOISE_MARGIN_WER` (None; the loop must not start while None): from B0 seeds
  42 / 43 / 44.
- `B0_WER` and `R25_PROXY_WER` rows (trained by the next agent).
- `TOL_WER` (placeholder 1.0): the human confirms.
- GPU: GPU 1 had only ~4.3 GB free (44.7 / 49.1 GB used by another process)
  during this task. Evaluation fits; a proxy training run needs ~20 GB or more.
  Re-check `nvidia-smi -i 1`; if it is still busy, ask the human for a GPU and
  set it in `research/config.sh`.

## First steps for the next agent

1. Environment lines above, `bash prepare.sh`, `CUDA_VISIBLE_DEVICES=1 python3
   research/smoke_test.py`, `bash research/run_experiment.sh --dry-run`.
2. Follow program.md Setup 1-7: create `autoresearch/<tag>`, calibrate (B0 x 3
   seeds, R25-proxy), freeze constants with a commit, append B0 / R25-proxy rows,
   confirm with the human, start the loop.
3. A short first probe is useful before the 30-min calibration:
   `bash research/run_experiment.sh --batches 200 --run-id probe-200` (checks
   that training, `proxy-final.pt` and the summary block work on the chosen GPU,
   and gives a batches-per-minute estimate).

## Known limits

- The proxy is Stage-1, non-causal and frozen; only promoted full stage1.sh ->
  stage2.sh -> stage3.sh runs (with B0 as control) count as conclusions.
- GPUs are shared with other users' jobs; the batch budget (not wall clock) keeps
  runs comparable, the timeout catches stalls.
- The bitrate cap is 125 bit/s (half-bitrate framing, agreed).
- Evaluation uses precomputed fbank for both offline and streaming modes, so
  TARGET25 here can differ slightly from `streaming_decode.py`, which computes
  fbank on the fly with kaldifeat.
