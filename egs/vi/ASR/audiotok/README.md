# audiotok: a streaming audio tokenizer trained inside a Zipformer

## 1. Goal and idea

The deliverable is the streaming **`AudioTokenizerBottleneck`** in
[`audio_tokenizer.py`](audio_tokenizer.py). Its FSQ `indexes` (one integer per
encoder frame, in `[0, prod(fsq_levels))`) **are the audio tokens**. The ASR
Zipformer is only the training vehicle: it provides a loss (RNN-T) that forces
the bottleneck to keep linguistically useful information. The
gipformer1.5-68M-rnnt `model.pt` is a **warm start** so training is fast, not
the product.

Data flow (the bottleneck sits at the end of `forward_encoder`, with `indexes`
tapped out):

```mermaid
flowchart LR
  f["fbank (80-dim, 100 Hz)"] --> emb["encoder_embed (/4 -> ~25 Hz)"]
  emb --> enc["Zipformer2 encoder (causal flag)"]
  enc --> tok
  subgraph tok ["AudioTokenizerBottleneck"]
    qin["quantizer_in_proj"] --> fsq["FSQ quantize -> indexes"]
    fsq --> qout["quantizer_out_proj"] --> cf["post-quantizer conformer (left-ctx, right-ctx=0)"]
  end
  tok -->|"embeds (N,T,512)"| joiner["decoder + joiner -> RNN-T loss"]
  fsq -.->|"indexes = AUDIO TOKENS"| out[("token stream")]
```

## 2. Layout

Key files in this recipe (everything else is inherited unchanged from the
LibriSpeech `zipformer` recipe):

- [`audio_tokenizer.py`](audio_tokenizer.py) — the bottleneck. Public surface:
  `forward(x, x_lens) -> (embeds, indexes)` (training / offline),
  `streaming_forward(x, x_lens, states) -> (embeds, indexes, states)` (chunked),
  `get_init_state`, module-level `stack_states` / `unstack_states`, and
  `flatten_states` / `unflatten_states` (used by export to concat the tokenizer
  cache into the exported state tensors). `codebook_size()` returns
  `prod(fsq_levels)`. `bypass_quantizer` is an ablation switch.
- [`model.py`](model.py) — `AsrModel` takes `audio_tokenizer=None`; the
  `forward_encoder` splice runs the tokenizer after the encoder. The
  `disable_audio_tokenizer` flag turns it off for the no-tokenizer baseline.
- [`train.py`](train.py) — the tokenizer CLI flags, `get_audio_tokenizer_model`,
  `apply_freeze_pretrained` (Stage-1 freeze), `maybe_load_init_ckpt`
  (`--init-ckpt`, `strict=False`, weights only). Data uses `train_s1` through
  `train_s4`, with `test_s1` as the dev set.
- [`streaming_decode.py`](streaming_decode.py) — carries a per-stream
  `tok_states` alongside the encoder state and runs
  `audio_tokenizer.streaming_forward` after the encoder.
- [`export.py`](export.py) / [`export-onnx-streaming.py`](export-onnx-streaming.py)
  — fold the tokenizer into the streaming wrappers (`StreamingEncoderModel` /
  `OnnxEncoder`), concat the tokenizer cache into the state tensors, and expose
  the FSQ codes as an `audio_tokens` output.
- [`extract_tokens.py`](extract_tokens.py) — load a checkpoint, run chunked
  streaming, dump `{"id":..., "indexes":[...]}` per utterance.
- [`verify_tokens.py`](verify_tokens.py) — `--mode correctness|stats|wer|all`.
- [`../local/prepare_manifests.py`](../local/prepare_manifests.py) — NeMo JSONL ->
  Lhotse Recording/Supervision/Cut; strips `language Vietnamese<asr_text>` and
  uppercases.
- [`../local/compute_fbank.py`](../local/compute_fbank.py) — 80-dim
  fbank, train speed-perturbed (0.9/1.1).
- [`../prepare.sh`](../prepare.sh) — stage 0 download BPE, stage 1 manifests,
  stage 2 fbank.

## 3. What is done vs pending

Done:
- [x] Recipe copied from `egs/librispeech/ASR/zipformer` (symlinked helpers
      de-referenced so the LibriSpeech tree is untouched).
- [x] Data prep: prefix stripped, transcripts uppercased.
- [x] gipformer1.5 BPE wired in (`data/lang_bpe_2000/`, vocab 2000) so the
      decoder/joiner output layer warm-starts too.
- [x] Bottleneck wired into `forward_encoder`; CLI flags + builder in `train.py`.
- [x] Stage-1 freeze (`--freeze-pretrained`) + `--init-ckpt` warm start.
- [x] Streaming cache threaded through `streaming_decode.py`.
- [x] ONNX + jit export fold the tokenizer in and emit `audio_tokens`.
- [x] `extract_tokens.py` and `verify_tokens.py` (`--mode correctness` passes).

Two drop-in fixes were applied — **do not reintroduce the original bugs**:
1. `LConvLayer`: `forward` / `streaming_forward` names and signatures were
   swapped in the drop-in. `forward` does the left-pad; `streaming_forward`
   takes/returns a `cache`.
2. `RepeatedConformerLayer.streaming_forward` masks the **initial zero-cache**
   slots (via `cache_valid`) in the attention bias, otherwise offline vs
   streaming `indexes` diverge during warm-up.

Pending (checklist):
- [ ] Fetch gipformer1.5 `model.pt`.
- [ ] Run Stage 1 (frozen, non-causal), then Stage 2 (causal, unfrozen).
- [ ] Run the three `verify_tokens.py` modes.
- [ ] Sweep the knobs (section 6) and pick an operating point.
- [ ] Export and sanity-check the token stream in sherpa-onnx.

## 4. Run order

All commands run from `egs/vi/ASR`.

### Prepare
```bash
bash prepare.sh \
  --train-s1 /path/to/train_s1.jsonl \
  --train-s2 /path/to/train_s2.jsonl \
  --train-s3 /path/to/train_s3.jsonl \
  --train-s4 /path/to/train_s4.jsonl \
  --test-s1 /path/to/test_s1.jsonl
```
Downloads the gipformer1.5 BPE, builds Lhotse manifests, computes fbank.
`test_s1` is the dev/test set.

### Stage 1 — non-causal, frozen, train the tokenizer only
```bash
python3 audiotok/train.py \
  --world-size 1 --num-epochs 20 --start-epoch 1 \
  --exp-dir audiotok/exp_stage1 \
  --bpe-model data/lang_bpe_2000/bpe.model \
  --use-audio-tokenizer 1 \
  --causal 0 \
  --freeze-pretrained 1 \
  --init-ckpt /path/to/gipformer1.5/model.pt \
  --max-duration 500
```
Only `audio_tokenizer.*` should be missing in the init-ckpt log (plus
decoder/joiner output if the BPE ever differs).

### Stage 2 — causal, unfrozen, warm-start from Stage 1
```bash
python3 audiotok/train.py \
  --world-size 1 --num-epochs 30 --start-epoch 1 \
  --exp-dir audiotok/exp_stage2 \
  --bpe-model data/lang_bpe_2000/bpe.model \
  --use-audio-tokenizer 1 \
  --causal 1 --chunk-size 16,32,64,-1 --left-context-frames 64,128,256,-1 \
  --init-ckpt audiotok/exp_stage1/epoch-20.pt \
  --max-duration 500
```
Fresh `exp_dir`, `start_epoch 1`, fresh optimizer/scheduler; the Stage-1
`audio_tokenizer.*` keys load via `--init-ckpt`. Nothing should be missing.

### Verify / extract / export
```bash
# correctness needs no checkpoint; stats/wer load one
python3 audiotok/verify_tokens.py --mode correctness
python3 audiotok/verify_tokens.py --mode stats \
  --checkpoint audiotok/exp_stage2/epoch-30.pt --use-audio-tokenizer 1 --causal 1
python3 audiotok/verify_tokens.py --mode wer \
  --checkpoint audiotok/exp_stage2/epoch-30.pt --use-audio-tokenizer 1 --causal 1

python3 audiotok/extract_tokens.py \
  --checkpoint audiotok/exp_stage2/epoch-30.pt \
  --use-audio-tokenizer 1 --causal 1 --chunk-size 32 --left-context-frames 256 \
  --cuts data/fbank/vi_cuts_test_s1.jsonl.gz \
  --output audiotok/exp_stage2/tokens_test.jsonl

python3 audiotok/export-onnx-streaming.py \
  --exp-dir audiotok/exp_stage2 --epoch 30 --avg 1 \
  --bpe-model data/lang_bpe_2000/bpe.model \
  --use-audio-tokenizer 1 --causal 1 --chunk-size 32 --left-context-frames 256
```

## 5. Current defaults (the baseline for experiments)

From [`train.py`](train.py):
- `--fsq-levels 8,5,5,5` -> codebook size 1000, ~10 bits/frame.
- `--tokenizer-num-layers 2`, `--tokenizer-heads 8`.
- `--tokenizer-left-context 128`, `--tokenizer-right-context 0` (**must stay 0**).
- `--quant-skip-prob-start 0`, `--quant-skip-prob-end 0`,
  `--quant-skip-warmup-batches 1` (skip effectively off).
- `--stop-gradient-from-quantizer False` (encoder gets gradient through codes).
- Token rate ~25 Hz, so the default bitrate is ~25 * log2(1000) ≈ **250 bit/s**.

## 6. Experiments toward a good tokenizer

Change one knob, read the matching metric.

- **Capacity / bitrate** — sweep `--fsq-levels` (e.g. `8,8,8` ≈ 512,
  `8,5,5,5` = 1000, `8,8,5,5,5` = 8000). Read the WER ablation gap
  (bypass vs quantized) and codebook perplexity / utilization. Goal: the
  smallest bitrate that keeps the quantized-vs-bypass WER gap small.
- **Streaming context** — sweep `--tokenizer-left-context` (64 / 128 / 256) and
  the Stage-2 `--chunk-size` / `--left-context-frames`. Watch streaming WER and
  offline-vs-streaming parity.
- **Post-quantizer depth** — `--tokenizer-num-layers` 0 / 2 / 4. 0 isolates the
  raw FSQ codes (no conformer smoothing).
- **Quantizer skip schedule** — `--quant-skip-prob-start/end` and
  `--quant-skip-warmup-batches` to stabilize early Stage 1; track codebook
  utilization over time.
- **Gradient coupling** — `--stop-gradient-from-quantizer` on/off: does the
  encoder adapt to the discrete codes or not.
- **Freeze schedule** — Stage-1 length (epochs) before unfreezing; whether to
  keep decoder/joiner frozen longer into Stage 2.
- **Codebook collapse watch** — utilization and perplexity from
  `verify_tokens.py --mode stats`; flag the dead-code fraction.

Suggested order: lock a sane bitrate (fsq-levels) and streaming context first,
then tune the skip schedule / gradient coupling, then revisit depth and freeze
length for the final squeeze.

## 7. Metrics and acceptance

"Good" tokenizer:
- **Correctness passes** — range, determinism, offline/streaming parity,
  stack/unstack round-trip, batched == single. (`--mode correctness`.)
- **Healthy codebook** — high utilization, perplexity near `log2(codebook)`,
  no large dead-code fraction. (`--mode stats`.)
- **WER within target margin** of the no-tokenizer baseline, at an acceptable
  bitrate; the bypass-vs-quantized gap is the information lost to
  discretization. (`--mode wer`.)

The three verify modes are the standing scorecard. Tier 3 (phonetic PNMI/ABX,
resynthesis) is out of scope for now but is the natural next evaluation.

## 8. Gotchas

- Keep `--tokenizer-right-context 0` so the tokenizer stays streaming in both
  stages; only the Zipformer `--causal` flag changes between stages.
- Keep the quantizer in fp32 (autocast is disabled on purpose) and keep the
  0.1 scaled init on `quantizer_in_proj` / `quantizer_out_proj` — default
  `nn.Linear` init collapses this quantizer.
- Do not change `encoder_out_lens` after the bottleneck; the joiner boundary
  uses the encoder length.
- A module can have only one parent, so export **moves** `audio_tokenizer` into
  the wrapper (sets `model.audio_tokenizer = None` first).
- `torch.jit.script` keeps a Python dependency (`LinearProjQuantizer.forward`
  is `@torch.jit.ignore` because `torch_autocast` is not scriptable). Prefer the
  ONNX path, which traces eagerly and is what gipformer ships.
