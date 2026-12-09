# audiotok_125: a 12.5 Hz streaming audio tokenizer

Same idea as the 25 Hz reference recipe in [`../ASR`](../ASR/audiotok/README.md)
(which stays unchanged): the FSQ `indexes` of `AudioTokenizerBottleneck` are the
audio tokens, and a warm-started gipformer1.5 Zipformer RNN-T is the training
vehicle. The only model change is the token rate: the tokenizer downsamples the
25 Hz encoder output to **12.5 Hz** before quantization and upsamples back to
25 Hz before the joiner, so the gipformer encoder, decoder and joiner, the RNN-T
loss and every length computation outside the tokenizer stay exactly as in
`../ASR`.

```mermaid
flowchart LR
  fbank["fbank 100 Hz"] --> embed["encoder_embed, about 50 Hz"]
  embed --> enc["Zipformer2, 25 Hz, gipformer"]
  enc --> down["TokenDownsample: causal stride-2 conv, kernel 2 or 4"]
  down --> fsq["FSQ, indexes at 12.5 Hz"]
  fsq --> conf["post-quantizer conformer, 12.5 Hz"]
  conf --> up["TokenUpsample: repeat + per-phase Linear, 25 Hz"]
  up --> joiner["gipformer decoder + joiner, 25 Hz"]
  fsq -.->|"audio tokens 12.5 Hz"| out[("token stream")]
```

## Defaults

- `--tokenizer-downsample 2`: 12.5 Hz tokens, 80 ms per token. `1` is the
  original 25 Hz tokenizer and loads `../ASR` checkpoints (used for reference rows).
- `--tokenizer-downsample-kernel 2`: non-overlapping pairs (concat + Linear, same
  as `Conv1d(kernel=2, stride=2)`), no streaming cache. `4`: causal
  `Conv1d(kernel=4, stride=2)`; each token also sees the previous 2 encoder
  frames, and streaming carries a `down_cache` of shape `(N, 512, 2)`.
  Both start as the mean of the current pair.
- `--tokenizer-left-context 64`: in token frames (5.12 s, same span as 128 at 25 Hz).
- `--fsq-levels 8,5,5,5`: 1000 codes, 12.5 x log2(1000) = **124.6 bit/s**
  (the 25 Hz recipe is 249 bit/s).
- The upsampler starts as a plain repeat (its Linear is zero-initialized). It
  cannot add token information; capacity belongs before the quantizer.

## Streaming

- `--chunk-size` is counted in 50 Hz frames and must be a multiple of
  `2 * downsample` (4): each chunk gives `chunk_size / 2` encoder frames and
  `chunk_size / 4` tokens. `16, 32, 64` are fine; 32 = 640 ms = 8 tokens.
  `train.py` and the export scripts check this.
- No added latency: a token pair never straddles a chunk. Tokens come out on an
  80 ms grid. The tokenizer attention cache is half the size (64 frames).
- State layout: one `(cached_key, cached_val, cached_conv, cache_valid)` tuple
  per conformer layer, plus a trailing `(down_cache,)` only when
  `kernel > downsample`. `stack_states` / `unstack_states` /
  `flatten_states` / `unflatten_states(flat, has_down_cache)` handle both.
- ONNX (`export-onnx-streaming.py`, opset 14): the encoder outputs
  `audio_tokens` of shape `(N, chunk_size / 4)`; with kernel 4 it has one extra
  state `cached_tok_down`. Metadata: `tokenizer_downsample`, `audio_token_rate`,
  `audio_token_shift_ms`, `tokenizer_down_cache`, `codebook_size`.

## What differs from ../ASR

- `audiotok/audio_tokenizer.py`: `TokenDownsample`, `TokenUpsample`,
  `token_lens`, the optional `down_cache`, generic state helpers, and FSQ levels
  rounded (checkpoint averaging turns 5 into 4.9999962, which silently breaks
  the odd/even grid offset in the 25 Hz recipe too).
- `audiotok/train.py`: `--tokenizer-downsample`, `--tokenizer-downsample-kernel`,
  `--tokenizer-left-context 64`, chunk-size validation, the proxy budget
  `--max-train-batches` / `--max-train-minutes` (save `exp-dir/proxy-final.pt`, exit),
  and `map_noncausal_depthwise`: a causal model warm-started from a non-causal
  checkpoint (stage3 from stage2, L2 from L1) gets its depthwise convs mapped
  instead of left random (the 25 Hz recipe loses all 32 of them).
- `audiotok/extract_tokens.py`: token lengths, trims the streaming tail padding.
- `audiotok/verify_tokens.py`: correctness for ds1 / ds2-k2 / ds2-k4 / the CLI
  config, token-length stats, `--device`.
- `audiotok/export.py`, `audiotok/export-onnx-streaming.py`: `down_cache`,
  chunk-size assert, metadata, opset 14.
- `audiotok/streaming_decode.py`: `kaldifeat` imported lazily (only its own
  on-the-fly fbank needs it; it is not installed in the `audiotok` env).
- Stage scripts: renamed to the 3-stage layout (see Run), shared code in
  `common.sh`, tokenizer variables, `--dry-run 1`, DDP ports 12374-12376 (ASR
  uses 1236x).
- `data`, `local`, `shared` are symlinks; `prepare.sh` (re)creates them. The
  root `.gitignore` ignores `data`, so run `bash prepare.sh` after a fresh clone.

## Run

All commands run from `icefall/egs/vi/audiotok_125`:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate audiotok
export PYTHONPATH=$(cd ../../.. && pwd):$PWD/audiotok
bash prepare.sh                        # link ../ASR/data
```

Full pipeline, three stages (same budgets as the 25 Hz run that produced TARGET25):

| Stage | Script | Trains | Attention | Init | Epochs | Exp dir | `../ASR` name |
|---|---|---|---|---|---|---|---|
| 1 | `stage1.sh` | tokenizer only (encoder, decoder, joiner frozen) | full (`--causal 0`) | gipformer `model.pt` | 10 | `audiotok/exp_stage1` | `stage1.sh` / `exp_stage1` |
| 2 | `stage2.sh` | everything | full (`--causal 0`) | `exp_stage1/epoch-10.pt` | 6 | `audiotok/exp_stage2` | `stage1a.sh` / `exp_stage1a` |
| 3 (target) | `stage3.sh` | everything | causal, chunk `16,32,64,-1`, left `64,128,256,-1` | `exp_stage2/epoch-6.pt` | 20 | `audiotok/exp_stage3` | `stage2.sh` / `exp_stage2` (TARGET25) |

```bash
bash stage1.sh
bash stage2.sh
bash stage3.sh
bash stage3.sh --from-scratch 1   # causal from random init -> audiotok/exp_stage3_scratch
# options: --gpus 2,3 --world-size 2 --tokenizer-downsample-kernel 4 ...
# --dry-run 1 prints the resolved train.py command without training
```

`common.sh` holds the shared setup (conda, checks, `PYTHONPATH`, tokenizer
flags, `train.py` call); each `stageN.sh` only sets its defaults and stage flags.

Checks, evaluation, tokens, export:

```bash
python3 audiotok/verify_tokens.py --mode correctness --device cpu
CUDA_VISIBLE_DEVICES=1 python3 research/smoke_test.py
python3 research/evaluate.py --mode streaming --exp-dir audiotok/exp_stage3 \
  --epoch 20 --avg 5 --use-averaged-model 1 --causal 1 --chunk-size 32 --left-context-frames 256
python3 audiotok/extract_tokens.py --checkpoint audiotok/exp_stage3/epoch-20.pt \
  --use-audio-tokenizer 1 --causal 1 --chunk-size 32 --left-context-frames 256 \
  --cuts data/fbank/vi_cuts_test_s1.jsonl.gz --output audiotok/exp_stage3/tokens_test.jsonl
python3 audiotok/export-onnx-streaming.py --exp-dir audiotok/exp_stage3 --epoch 20 --avg 5 \
  --tokens data/lang_bpe_2000/tokens.txt --use-audio-tokenizer 1 \
  --causal 1 --chunk-size 32 --left-context-frames 256
```

## Research (autonomous campaign)

[`research/`](research/) is an autoresearch-style harness run as a 4-day
autonomous campaign on GPUs 2-7: fixed budgets and a fixed evaluation
(`research/evaluate.py`, full `test_s1` greedy WER plus gates) at three levels
(L1 frozen Stage-1 proxy, L2 short causal proxy, L3 shortened full chain), a git
keep/discard loop, an always-on job scheduler, and a cron-triggered headless
cursor-agent that wakes every 20 min. The agent's instructions are
[`research/program.md`](research/program.md); start with
[`research/HANDOFF.md`](research/HANDOFF.md).

```bash
bash research/start_campaign.sh --tag dec10   # start (when GPUs 2-7 are free)
python3 research/status.py                    # digest: phase, GPUs, queue, results
bash research/stop_campaign.sh                # stop (running jobs finish)
```

Reference results on test_s1 (760 utts, greedy):

| id | WER | bit/s | notes |
|---|---|---|---|
| CEILING | 4.31 | n/a | gipformer, no tokenizer, offline |
| TARGET25 | 7.82 | 249 | `../ASR` exp_stage2 epoch 20 avg 5, streaming chunk 32 / left 256: final score to beat |
| init125 | (>100) | 125 | untrained 12.5 Hz tokenizer, pipeline check only |
