#!/usr/bin/env python3
"""Check that the discrete FSQ tokens are well-formed and carry ASR content.

Modes (``--mode``):

- correctness: index range and determinism, offline vs chunked-streaming
  parity after the left-context warm-up, and stack/unstack plus batched
  streaming. Runs on the tokenizer module itself, so it does not need a
  checkpoint. Covers downsample 1, downsample 2 kernel 2, downsample 2 kernel 4
  and the configuration given on the command line.
- stats: codebook utilization, entropy, perplexity, and token/bit rate on a
  dev CutSet. Needs ``--checkpoint``.
- wer: greedy-search WER for baseline (tokenizer off) vs quantized vs
  quant-skip bypass. The bypass-vs-quantized gap is the information lost to
  discretization. Needs ``--checkpoint``.
- all: the three modes above.

Run from ``egs/vi/audiotok_125``.
"""

import argparse
import logging
import math
from collections import Counter

import sentencepiece as spm
import torch
from audio_tokenizer import (
    AudioTokenizerBottleneck,
    stack_states,
    unstack_states,
)
from lhotse import load_manifest_lazy
from train import add_model_arguments, get_model, get_params

from icefall.checkpoint import load_checkpoint
from icefall.utils import AttributeDict


def get_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="correctness",
        choices=["correctness", "stats", "wer", "all"],
    )
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument(
        "--cuts",
        type=str,
        default="data/fbank/vi_cuts_test_s1.jsonl.gz",
    )
    parser.add_argument("--bpe-model", type=str, default="data/lang_bpe_2000/bpe.model")
    parser.add_argument("--max-utts", type=int, default=50)
    parser.add_argument(
        "--frame-rate",
        type=float,
        default=0.0,
        help="Token frames per second, used only if the CutSet has no duration. "
        "0 means 25 / --tokenizer-downsample.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    add_model_arguments(parser)
    return parser


def _tokenizer_for_test(
    device: torch.device,
    downsample: int = 1,
    downsample_kernel: int = 1,
    fsq_levels=(8, 5, 5, 5),
    num_conformer_layers: int = 2,
) -> AudioTokenizerBottleneck:
    tok = AudioTokenizerBottleneck(
        dim=32,
        fsq_levels=fsq_levels,
        num_conformer_layers=num_conformer_layers,
        conformer_heads=4,
        left_context=8,
        right_context=0,
        downsample=downsample,
        downsample_kernel=downsample_kernel,
    )
    return tok.to(device).eval()


def correctness_configs(params: AttributeDict):
    """(name, kwargs) for the fixed matrix plus the command-line configuration."""
    ds = int(params.tokenizer_downsample)
    kernel = int(params.tokenizer_downsample_kernel) if ds > 1 else 1
    configs = [
        ("ds1", dict(downsample=1, downsample_kernel=1)),
        ("ds2-k2", dict(downsample=2, downsample_kernel=2)),
        ("ds2-k4", dict(downsample=2, downsample_kernel=4)),
    ]
    configs.append(
        (
            f"cli(ds{ds}-k{kernel})",
            dict(
                downsample=ds,
                downsample_kernel=kernel,
                fsq_levels=tuple(int(v) for v in str(params.fsq_levels).split(",")),
                num_conformer_layers=int(params.tokenizer_num_layers),
            ),
        )
    )
    return configs


def _edit_distance(ref, hyp) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            if ref[i - 1] == hyp[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def _stream_indexes(tok, x, chunk: int):
    states = tok.get_init_state(x.size(0), x.device)
    parts = []
    t = x.size(1)
    for start in range(0, t, chunk):
        xb = x[:, start : start + chunk]
        lb = torch.full((x.size(0),), xb.size(1), device=x.device, dtype=torch.long)
        _, indexes, states = tok.streaming_forward(xb, lb, states)
        parts.append(indexes)
    return torch.cat(parts, dim=1), states


def check_correctness(device: torch.device, params: AttributeDict) -> None:
    for name, kwargs in correctness_configs(params):
        _check_one(device, name, **kwargs)
    logging.info("correctness: all configurations passed")


def _check_one(device: torch.device, name: str, **kwargs) -> None:
    torch.manual_seed(0)
    tok = _tokenizer_for_test(device, **kwargs)
    ds = tok.downsample
    n, t, d = 2, 48, 32
    x = torch.randn(n, t, d, device=device)
    lens = torch.full((n,), t, device=device, dtype=torch.long)
    emb_a, idx_a = tok(x, lens)
    _, idx_b = tok(x, lens)
    if not torch.equal(idx_a, idx_b):
        raise AssertionError(f"[{name}] eval indexes are not deterministic")
    n_tok = int(tok.token_lens(lens)[0])
    if idx_a.size(1) != n_tok or emb_a.size(1) != t:
        raise AssertionError(
            f"[{name}] shapes: indexes {tuple(idx_a.shape)} (want {n_tok} tokens), "
            f"embeds {tuple(emb_a.shape)} (want {t} frames)"
        )
    size = tok.codebook_size()
    if int(idx_a.min()) < 0 or int(idx_a.max()) >= size:
        raise AssertionError(
            f"[{name}] indexes outside [0, {size}): min={int(idx_a.min())} max={int(idx_a.max())}"
        )

    # Batched offline == single utterance for a shorter (odd-length) item.
    short = t - 11
    _, idx_short = tok(x[1:2, :short], torch.tensor([short], device=device))
    lens_mixed = torch.tensor([t, short], device=device)
    _, idx_mixed = tok(x, lens_mixed)
    if not torch.equal(idx_mixed[1:2, : idx_short.size(1)], idx_short):
        raise AssertionError(f"[{name}] batched offline indexes depend on padding")

    chunk = 4 * ds
    idx_s, _ = _stream_indexes(tok, x, chunk)
    left = tok.conformer.left_context if tok.conformer is not None else 0
    if not torch.equal(idx_a[:, left:], idx_s[:, left:]):
        mismatch = (idx_a[:, left:] != idx_s[:, left:]).sum().item()
        raise AssertionError(
            f"[{name}] offline vs streaming mismatch after left_context={left}: {mismatch} tokens"
        )

    # stack/unstack round-trip, and batched streaming equals N single streams.
    singles = []
    single_idx = []
    for i in range(n):
        states_i = tok.get_init_state(1, device)
        # run one chunk so the cache is nonzero
        _, idx_i, states_i = tok.streaming_forward(
            x[i : i + 1, :chunk],
            torch.tensor([chunk], device=device),
            states_i,
        )
        singles.append(states_i)
        single_idx.append(idx_i)
    stacked = stack_states(singles)
    restored = unstack_states(stacked, n)
    for i in range(n):
        for a, b in zip(singles[i], restored[i]):
            for ta, tb in zip(a, b):
                if not torch.equal(ta, tb):
                    raise AssertionError(f"[{name}] stack/unstack did not round-trip")
    _, batched_idx, _ = tok.streaming_forward(
        x[:, :chunk], torch.full((n,), chunk, device=device), stack_states(
            [tok.get_init_state(1, device) for _ in range(n)]
        )
    )
    cat_idx = torch.cat(single_idx, dim=0)
    if not torch.equal(batched_idx, cat_idx):
        raise AssertionError(f"[{name}] batched streaming indexes differ from single-stream runs")

    logging.info(
        f"correctness[{name}]: range, determinism, shapes, offline/streaming parity, "
        "stack/unstack, batched==single all passed "
        f"(codebook {size}, left_context {left}, down_cache {tok.has_down_cache})"
    )


def _load_model(params: AttributeDict, device: torch.device):
    if not params.checkpoint:
        raise SystemExit(f"--mode {params.mode} requires --checkpoint")
    if not params.use_audio_tokenizer:
        raise SystemExit("stats/wer require --use-audio-tokenizer 1")
    sp = spm.SentencePieceProcessor()
    sp.load(params.bpe_model)
    params.blank_id = sp.piece_to_id("<blk>")
    params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    params.vocab_size = sp.get_piece_size()
    params.context_size = 2
    model = get_model(params)
    load_checkpoint(params.checkpoint, model, strict=False)
    model.to(device)
    model.eval()
    return model, sp


def _iter_cuts(params: AttributeDict):
    cuts = load_manifest_lazy(params.cuts)
    n = 0
    for cut in cuts:
        yield cut
        n += 1
        if params.max_utts and n >= params.max_utts:
            break


def check_stats(model, params: AttributeDict, device: torch.device) -> None:
    tok = model.audio_tokenizer
    counts = Counter()
    n_frames = 0
    n_utts = 0
    total_dur = 0.0
    for cut in _iter_cuts(params):
        feats = torch.from_numpy(cut.load_features()).unsqueeze(0).to(device)
        lens = torch.tensor([feats.size(1)], device=device)
        # Disable the bottleneck inside forward_encoder so we quantize once, here.
        model.disable_audio_tokenizer = True
        with torch.no_grad():
            enc, enc_lens = model.forward_encoder(feats, lens)
            _, indexes = tok(enc, enc_lens)
        model.disable_audio_tokenizer = False
        n = int(tok.token_lens(enc_lens)[0])
        ids = indexes[0, :n].detach().cpu().tolist()
        counts.update(ids)
        n_frames += n
        total_dur += float(cut.duration)
        n_utts += 1
    if n_frames == 0:
        raise SystemExit("stats: no frames. Is the CutSet empty or missing features?")
    size = tok.codebook_size()
    used = len(counts)
    total = sum(counts.values())
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log(p)
    perplexity = math.exp(ent)
    default_rate = params.frame_rate or 25.0 / tok.downsample
    frame_rate = n_frames / total_dur if total_dur > 0 else default_rate
    bit_rate = frame_rate * math.log2(size)
    logging.info(
        f"stats: utts={n_utts} frames={n_frames} "
        f"utilization={used}/{size} ({used / size:.4f}) "
        f"entropy={ent:.3f} nats perplexity={perplexity:.1f} "
        f"frame_rate={frame_rate:.2f} Hz bit_rate={bit_rate:.1f} bit/s"
    )


def check_wer(model, sp, params: AttributeDict, device: torch.device) -> None:
    from beam_search import greedy_search_batch

    modes = (
        ("baseline", True, False),
        ("quantized", False, False),
        ("bypass", False, True),
    )
    rows = []
    for name, disabled, bypass in modes:
        model.disable_audio_tokenizer = disabled
        model.audio_tokenizer.bypass_quantizer = bypass
        ref_words = 0
        errs = 0
        n = 0
        for cut in _iter_cuts(params):
            feats = torch.from_numpy(cut.load_features()).unsqueeze(0).to(device)
            lens = torch.tensor([feats.size(1)], device=device)
            with torch.no_grad():
                enc, enc_lens = model.forward_encoder(feats, lens)
                hyps = greedy_search_batch(model, enc, enc_lens)
            hyp = sp.decode(hyps[0]).split()
            ref = cut.supervisions[0].text.split()
            errs += _edit_distance(ref, hyp)
            ref_words += max(len(ref), 1)
            n += 1
        wer = 100.0 * errs / ref_words
        rows.append((name, n, wer))
        logging.info(f"wer[{name}]: {wer:.2f}% on {n} utts ({errs} errors / {ref_words} words)")
    model.disable_audio_tokenizer = False
    model.audio_tokenizer.bypass_quantizer = False
    by_name = {name: wer for name, _, wer in rows}
    if "bypass" in by_name and "quantized" in by_name:
        logging.info(
            "wer gap bypass->quantized: "
            f"{by_name['quantized'] - by_name['bypass']:+.2f} points "
            "(discretization cost)"
        )


def main():
    args = get_parser().parse_args()
    params = get_params()
    params.update(vars(args))
    if params.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(params.device)
    logging.info(f"device: {device}")

    if params.mode in ("correctness", "all"):
        check_correctness(device, params)
    if params.mode in ("stats", "wer", "all"):
        model, sp = _load_model(params, device)
        if params.mode in ("stats", "all"):
            check_stats(model, params, device)
        if params.mode in ("wer", "all"):
            check_wer(model, sp, params, device)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
    )
    main()
