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
- `--fsq-levels 4,4,4,4,4,4,4`: 16384 codes, 12.5 x log2(16384) = **175 bit/s**
  (the 25 Hz recipe at `8,5,5,5` is 249 bit/s).
- `--tokenizer-num-layers 2`, `--tokenizer-heads 8`: post-quantizer conformer.
  Stage 1 uses `--base-lr 0.02`. Stages 2 and 3 stay at 0.0045.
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
  `--tokenizer-left-context 64`, `--fsq-levels 4,4,4,4,4,4,4`, chunk-size
  validation, and `map_noncausal_depthwise`: a causal model warm-started from a
  non-causal checkpoint gets its depthwise convs mapped instead of left random
  (the 25 Hz recipe loses all 32 of them).
- `audiotok/extract_tokens.py`: token lengths, trims the streaming tail padding.
- `audiotok/verify_tokens.py`: correctness for ds1 / ds2-k2 / ds2-k4 / the CLI
  config, token-length stats, `--device`.
- `audiotok/export.py`, `audiotok/export-onnx-streaming.py`: `down_cache`,
  chunk-size assert, metadata, opset 14.
- `audiotok/streaming_decode.py`: `--checkpoint` loads a released file such
  as `avg-step-last5.pt`. Cuts that already have fbank use those frames;
  `kaldifeat` is imported only when a cut has audio and no features.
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
bash stage1-3.sh                  # stage 1 (5 epochs) then stage 3 (10 epochs); skips stage 2
# options: --gpus 2,3 --world-size 2 --tokenizer-downsample-kernel 4 ...
# --dry-run 1 prints the resolved train.py command without training
```

`common.sh` holds the shared setup (conda, checks, `PYTHONPATH`, tokenizer
flags, `train.py` call); each `stageN.sh` only sets its defaults and stage flags.
`../ASR` stays the 25 Hz recipe (`--tokenizer-downsample 1`, FSQ `8,5,5,5`,
left context 128).

## Released checkpoint

The weights to share are one file, `avg-step-last5.pt` (not stored in git). It
was trained by `stage1-3.sh` into `audiotok/exp_stage1-3/stage3`: stage 1 for 5
epochs, then causal stage 3 for 10 epochs. The average is the last five
step checkpoints, with FSQ level buffers taken from the newest of those saves.

On test_s1 (760 utts, greedy):

| setting | WER | bit/s |
|---|---:|---:|
| streaming, chunk 32 / left 256 | 6.88 | 175 |
| offline | 4.88 | 175 |

```bash
python3 audiotok/streaming_decode.py \
  --checkpoint /path/to/avg-step-last5.pt \
  --bpe-model data/lang_bpe_2000/bpe.model \
  --use-audio-tokenizer 1 \
  --decoding-method greedy_search \
  --causal 1 --chunk-size 32 --left-context-frames 256
python3 audiotok/extract_tokens.py --checkpoint /path/to/avg-step-last5.pt \
  --use-audio-tokenizer 1 --causal 1 --chunk-size 32 --left-context-frames 256 \
  --cuts data/fbank/vi_cuts_test_s1.jsonl.gz --output tokens_test.jsonl
python3 audiotok/verify_tokens.py --mode correctness --device cpu
```

Tokenizer flags can be omitted: the defaults in this folder match that file.
