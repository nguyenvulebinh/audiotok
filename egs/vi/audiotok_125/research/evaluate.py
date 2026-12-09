#!/usr/bin/env python3
"""Fixed evaluation for the audiotok_125 autoresearch loop. READ-ONLY for the agent.

Greedy-search WER on the full dev set (research/data/dev.jsonl.gz, 760 utts of
test_s1, precomputed fbank) plus token statistics and the loop's gates, printed
as one grep-able summary block.

Modes:
  offline    (L1) load --checkpoint (proxy-final.pt or any model.pt)
  streaming  (L2, L3, TARGET25) load --checkpoint, or average
             --exp-dir/--epoch/--avg, and decode chunk by chunk with the
             streaming_decode.py path

The model code comes from $AUDIOTOK_CODE_DIR (a job's code snapshot) if set,
else from audiotok/ next to this file. --level picks the reference used for the
progress line: L1 gap_closed vs B0/R25-proxy, L2 delta_vs_b0 vs B0_L2_WER,
L3/EVAL delta_vs_target25 vs TARGET25_CURVE[epoch].

Run from egs/vi/audiotok_125 with PYTHONPATH=<icefall>:audiotok, e.g.
  python3 research/evaluate.py --checkpoint research/runs/<commit>/proxy-final.pt <EXTRA_FLAGS>
  python3 research/evaluate.py --mode streaming --exp-dir ../ASR/audiotok/exp_stage2 \
      --epoch 20 --avg 5 --use-averaged-model 1 --tokenizer-downsample 1 \
      --causal 1 --chunk-size 32 --left-context-frames 256 --skip-gates 1
"""

import argparse
import logging
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parent
RECIPE_DIR = RESEARCH_DIR.parent
CODE_DIR = os.environ.get("AUDIOTOK_CODE_DIR", str(RECIPE_DIR / "audiotok"))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, str(RESEARCH_DIR))

import kaldialign  # noqa: E402
import prepare_research as C  # noqa: E402
import sentencepiece as spm  # noqa: E402
import torch  # noqa: E402
from lhotse import load_manifest  # noqa: E402
from train import add_model_arguments, get_model, get_params  # noqa: E402

from icefall.checkpoint import (  # noqa: E402
    average_checkpoints,
    average_checkpoints_with_averaged_model,
)
from icefall.utils import AttributeDict, str2bool  # noqa: E402

RESULTS_HEADER = (
    "job\tlevel\tcommit\tparent\tdev_wer\tgap_closed\tbitrate_bps\tperplexity"
    "\tmemory_gb\tstatus\tdescription"
)


def get_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", choices=["offline", "streaming"], default="offline")
    parser.add_argument("--checkpoint", type=str, default="", help="offline: weights to evaluate")
    parser.add_argument("--exp-dir", type=str, default="", help="streaming: experiment dir")
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--avg", type=int, default=5)
    parser.add_argument("--use-averaged-model", type=str2bool, default=True)
    parser.add_argument("--no-tokenizer", type=str2bool, default=False,
                        help="Evaluate gipformer without the bottleneck (CEILING row).")
    parser.add_argument("--bpe-model", type=str, default="data/lang_bpe_2000/bpe.model")
    parser.add_argument("--cuts", type=str, default=str(C.DEV_CUTS))
    parser.add_argument("--max-utts", type=int, default=0,
                        help="Smoke tests only. The metric always uses the full dev set.")
    parser.add_argument("--max-duration", type=float, default=100.0,
                        help="Seconds of audio per offline decoding batch.")
    parser.add_argument("--num-decode-streams", type=int, default=50)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--min-free-gb", type=float, default=3.0,
                        help="Fall back to CPU if the visible GPU has less free memory.")
    parser.add_argument("--skip-gates", type=str2bool, default=False,
                        help="Reference rows only (CEILING, TARGET25, R25-proxy).")
    parser.add_argument("--name", type=str, default="", help="Row label for --record.")
    parser.add_argument("--record", type=str2bool, default=False,
                        help="Append a row to research/results.tsv.")
    parser.add_argument("--status", type=str, default="reference")
    parser.add_argument("--description", type=str, default="")
    parser.add_argument("--level", choices=["L1", "L2", "L3", "EVAL", "REF"], default="L1")
    parser.add_argument("--parent", type=str, default="-")
    parser.add_argument("--commit", type=str, default="", help="Defaults to git HEAD.")
    parser.add_argument("--summary-file", type=str, default="",
                        help="Also write the summary block to this file.")
    add_model_arguments(parser)
    return parser


def pick_device(choice: str, min_free_gb: float) -> torch.device:
    if choice == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    free, _ = torch.cuda.mem_get_info(0)
    if free / 2**30 < min_free_gb:
        logging.warning(
            f"GPU has {free / 2**30:.1f} GB free (< {min_free_gb} GB): falling back to CPU"
        )
        return torch.device("cpu")
    return torch.device("cuda", 0)


def build_model(params: AttributeDict, sp: spm.SentencePieceProcessor):
    params.blank_id = sp.piece_to_id("<blk>")
    params.unk_id = sp.piece_to_id("<unk>")
    params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    params.vocab_size = sp.get_piece_size()
    params.context_size = 2
    params.use_audio_tokenizer = not params.no_tokenizer
    return get_model(params)


def load_offline(model, path: str) -> dict:
    from train import map_noncausal_depthwise

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state, n_mapped = map_noncausal_depthwise(state, model)
    if n_mapped:
        logging.info(f"mapped {n_mapped} non-causal depthwise convs onto the causal model")
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("audio_tokenizer.")]
    # gipformer model.pt also ships a CTC head the transducer-only model does not use.
    bad_unexpected = [k for k in unexpected if not k.startswith("ctc_output.")]
    if bad_missing or bad_unexpected:
        raise SystemExit(
            f"checkpoint {path} does not match the model: missing={bad_missing[:8]} "
            f"unexpected={bad_unexpected[:8]}"
        )
    if missing:
        logging.info(f"{len(missing)} audio_tokenizer.* keys missing (fresh tokenizer)")
    return ckpt if isinstance(ckpt, dict) else {}


def load_streaming(model, params: AttributeDict, device: torch.device) -> None:
    exp = Path(params.exp_dir)
    if params.use_averaged_model:
        start = params.epoch - params.avg
        assert start >= 1, start
        state = average_checkpoints_with_averaged_model(
            filename_start=str(exp / f"epoch-{start}.pt"),
            filename_end=str(exp / f"epoch-{params.epoch}.pt"),
            device=device,
        )
    else:
        files = [str(exp / f"epoch-{i}.pt") for i in range(params.epoch - params.avg + 1, params.epoch + 1)]
        state = average_checkpoints(files, device=device)
    # Averaging drifts the FSQ constant buffers (8 -> 7.999999); take them from the
    # last checkpoint instead.
    end = torch.load(exp / f"epoch-{params.epoch}.pt", map_location=device, weights_only=False)["model"]
    for k in state:
        if k.endswith("quantizer._levels") or k.endswith("quantizer._basis"):
            state[k] = end[k]
    model.load_state_dict(state)


def iter_cuts(params: AttributeDict):
    cuts = load_manifest(params.cuts)
    n = 0
    for c in cuts:
        yield c
        n += 1
        if params.max_utts and n >= params.max_utts:
            break


def word_errors(ref: str, hyp: str):
    r = ref.split()
    return kaldialign.edit_distance(r, hyp.split())["total"], len(r)


@torch.no_grad()
def eval_offline(model, sp, params, device):
    from beam_search import greedy_search_batch
    from torch.nn.utils.rnn import pad_sequence

    tok = model.audio_tokenizer
    errs = words = 0
    counts = Counter()
    n_tokens = 0
    dur = 0.0
    n_utts = 0

    def run_batch(batch):
        nonlocal errs, words, n_tokens, n_utts
        feats = [torch.from_numpy(c.load_features()) for c in batch]
        lens = torch.tensor([f.size(0) for f in feats], device=device)
        x = pad_sequence(feats, batch_first=True, padding_value=math.log(1e-10)).to(device)
        model.disable_audio_tokenizer = True
        enc, enc_lens = model.forward_encoder(x, lens)
        model.disable_audio_tokenizer = False
        if tok is not None:
            enc, indexes = tok(enc, enc_lens)
            t_lens = tok.token_lens(enc_lens)
            for i in range(len(batch)):
                ids = indexes[i, : int(t_lens[i])].tolist()
                counts.update(ids)
                n_tokens += len(ids)
        hyps = greedy_search_batch(model, enc, enc_lens)
        for c, h in zip(batch, hyps):
            e, w = word_errors(c.supervisions[0].text, sp.decode(h))
            errs += e
            words += w
            n_utts += 1

    batch, batch_dur = [], 0.0
    for c in iter_cuts(params):
        dur += c.duration
        if batch and batch_dur + c.duration > params.max_duration:
            run_batch(batch)
            batch, batch_dur = [], 0.0
        batch.append(c)
        batch_dur += c.duration
    if batch:
        run_batch(batch)
    return errs, words, n_utts, counts, n_tokens, dur


@torch.no_grad()
def eval_streaming(model, sp, params, device):
    from decode_stream import DecodeStream
    from streaming_decode import decode_one_chunk, get_init_states

    params.decoding_method = "greedy_search"
    params.chunk_size = int(params.chunk_size)
    params.left_context_frames = int(params.left_context_frames)
    errs = words = n_utts = 0
    dur = 0.0
    streams = []

    def drain(force: bool):
        nonlocal errs, words, n_utts
        while streams and (force or len(streams) >= params.num_decode_streams):
            finished = decode_one_chunk(params=params, model=model, decode_streams=streams)
            for i in sorted(finished, reverse=True):
                s = streams[i]
                e, w = word_errors(s.ground_truth, sp.decode(s.decoding_result()))
                errs += e
                words += w
                n_utts += 1
                del streams[i]
            if not force:
                break

    for c in iter_cuts(params):
        dur += c.duration
        s = DecodeStream(
            params=params,
            cut_id=c.id,
            initial_states=get_init_states(model=model, batch_size=1, device=device),
            device=device,
        )
        tok = model.audio_tokenizer
        s.tok_states = tok.get_init_state(batch_size=1, device=device) if tok is not None else []
        s.set_features(torch.from_numpy(c.load_features()).to(device), tail_pad_len=30)
        s.ground_truth = c.supervisions[0].text
        streams.append(s)
        while len(streams) >= params.num_decode_streams:
            drain(force=False)
    drain(force=True)
    return errs, words, n_utts, dur


@torch.no_grad()
def token_stats_offline(model, params, device):
    """Token statistics for streaming-mode models (offline pass, chunk-causal encoder)."""
    params_off = AttributeDict(dict(params))
    params_off.decoding_method = "greedy_search"
    errs, words, n, counts, n_tokens, dur = eval_offline(model, _NullSP(), params_off, device)
    return counts, n_tokens, dur


class _NullSP:
    def decode(self, ids):
        return ""


def correctness_gate(params: AttributeDict) -> bool:
    from verify_tokens import check_correctness

    try:
        check_correctness(torch.device("cpu"), params)
        return True
    except AssertionError as e:
        logging.error(f"correctness failed: {e}")
        return False


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=7", "HEAD"], cwd=RECIPE_DIR, text=True
        ).strip()
    except Exception:
        return "nogit"


def main():
    args = get_parser().parse_args()
    params = get_params()
    params.update(vars(args))
    t0 = time.time()

    if params.mode == "streaming":
        params.causal = True
        if not params.exp_dir and not params.checkpoint:
            raise SystemExit("--mode streaming requires --exp-dir or --checkpoint")
    elif not params.checkpoint:
        raise SystemExit("--mode offline requires --checkpoint")

    device = pick_device(params.device, params.min_free_gb)
    logging.info(f"device: {device}")
    sp = spm.SentencePieceProcessor()
    sp.load(params.bpe_model)
    model = build_model(params, sp)

    ckpt_meta = {}
    if params.checkpoint:
        ckpt_meta = load_offline(model, params.checkpoint)
        model.to(device)
    else:
        model.to(device)
        load_streaming(model, params, device)
    model.eval()
    model.device = device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tok = model.audio_tokenizer
    if params.mode == "offline":
        errs, words, n_utts, counts, n_tokens, dur = eval_offline(model, sp, params, device)
    else:
        errs, words, n_utts, dur = eval_streaming(model, sp, params, device)
        counts, n_tokens = Counter(), 0
        if tok is not None:
            counts, n_tokens, _ = token_stats_offline(model, params, device)

    dev_wer = 100.0 * errs / max(words, 1)
    s = {"name": params.name or Path(params.checkpoint or params.exp_dir).as_posix(),
         "mode": params.mode, "dev_wer": f"{dev_wer:.2f}", "num_utts": str(n_utts),
         "num_words": str(words)}

    gate_fail = []
    if tok is not None:
        size = tok.codebook_size()
        rate = n_tokens / dur if dur > 0 else 0.0
        total = sum(counts.values())
        ent = -sum((v / total) * math.log(v / total) for v in counts.values()) if total else 0.0
        nominal = 25.0 / tok.downsample
        bitrate = C.bitrate_bps(size, nominal)
        s.update({
            "bitrate_bps": f"{bitrate:.1f}",
            "token_rate_hz": f"{nominal:.2f}",
            "measured_tok_per_s": f"{rate:.2f}",
            "codebook_size": str(size),
            "perplexity": f"{math.exp(ent):.1f}",
            "utilization": f"{len(counts) / size:.3f}",
            "dead_code_frac": f"{1 - len(counts) / size:.3f}",
            "tokenizer_params_M": f"{sum(p.numel() for p in tok.parameters()) / 1e6:.2f}",
        })
        if bitrate > C.BITRATE_CAP_BPS + 1e-6:
            gate_fail.append(f"bitrate {bitrate:.1f} > {C.BITRATE_CAP_BPS}")
        if abs(nominal - C.TOKEN_RATE_HZ) > C.TOKEN_RATE_TOL_HZ:
            gate_fail.append(f"token_rate {nominal:.2f} != {C.TOKEN_RATE_HZ}")
        if n_tokens and rate < 0.9 * nominal:
            gate_fail.append(f"measured {rate:.2f} tok/s far below nominal {nominal:.2f}")
        if not correctness_gate(params):
            gate_fail.append("correctness")
    else:
        s.update({"bitrate_bps": "n/a", "token_rate_hz": "n/a", "perplexity": "n/a",
                  "utilization": "n/a"})
        gate_fail.append("no tokenizer")

    s["level"] = params.level
    s["gap_closed"] = "n/a"
    margin = C.NOISE_MARGIN_WER
    if params.level == "L1":
        if C.B0_WER is not None and C.R25_PROXY_WER is not None and C.B0_WER != C.R25_PROXY_WER:
            s["gap_closed"] = f"{(C.B0_WER - dev_wer) / (C.B0_WER - C.R25_PROXY_WER):.3f}"
    elif params.level == "L2":
        margin = C.L2_NOISE_MARGIN
        if C.B0_L2_WER is not None:
            s["delta_vs_b0"] = f"{C.B0_L2_WER - dev_wer:+.2f}"
    elif params.level in ("L3", "EVAL") and not params.checkpoint:
        s["epoch"] = str(params.epoch)
        t = C.TARGET25_CURVE.get(params.epoch)
        if t is not None:
            s["target25_at_epoch"] = f"{t:.2f}"
            s["delta_vs_target25"] = f"{dev_wer - t:+.2f}"
    if "loss_finite" in ckpt_meta:
        s["train_loss"] = f"{ckpt_meta['train_loss']:.4f}"
        s["train_batches"] = str(ckpt_meta["batch_idx_train"])
        s["train_seconds"] = f"{ckpt_meta['train_seconds']:.0f}"
        s["peak_vram_mb"] = f"{ckpt_meta['peak_vram_mb']:.0f}"
        if not ckpt_meta["loss_finite"]:
            gate_fail.append("non-finite train loss")
    else:
        s["train_seconds"] = "n/a"
        s["peak_vram_mb"] = (
            f"{torch.cuda.max_memory_allocated() / 2**20:.0f}" if device.type == "cuda" else "0"
        )
    s["eval_seconds"] = f"{time.time() - t0:.0f}"
    s["eval_device"] = str(device)
    s["noise_margin"] = "uncalibrated" if margin is None else f"{margin:.2f}"
    if params.max_utts:
        s["note"] = f"smoke test on {n_utts} utts, not the metric"
    s["gates"] = "skipped" if params.skip_gates else ("pass" if not gate_fail else "fail: " + "; ".join(gate_fail))

    lines = ["---"] + [f"{k + ':':<20}{v}" for k, v in s.items()]
    block = "\n".join(lines)
    print(block, flush=True)
    if params.summary_file:
        Path(params.summary_file).parent.mkdir(parents=True, exist_ok=True)
        Path(params.summary_file).write_text(block + "\n")

    if params.record:
        tsv = RESEARCH_DIR / "results.tsv"
        if not tsv.exists():
            tsv.write_text(RESULTS_HEADER + "\n")
        mem_gb = float(s["peak_vram_mb"]) / 1024 if s["peak_vram_mb"] not in ("n/a",) else 0.0
        desc = params.description or s["name"]
        row = [params.name or git_commit(), params.level, params.commit or git_commit(),
               params.parent, s["dev_wer"], s["gap_closed"], s["bitrate_bps"],
               s["perplexity"], f"{mem_gb:.1f}", params.status, desc]
        with open(tsv, "a") as f:
            f.write("\t".join(row) + "\n")
        logging.info(f"recorded row in {tsv}")


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
    )
    main()
