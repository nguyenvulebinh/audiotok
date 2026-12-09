#!/usr/bin/env python3
"""Dump streaming FSQ audio-token indexes for a CutSet.

For each utterance this runs ``encoder_embed.streaming_forward``, then
``encoder.streaming_forward``, then ``audio_tokenizer.streaming_forward``,
and writes one JSON object per line::

    {"id": "...", "indexes": [int, ...]}

The indexes are the audio tokens (12.5 Hz with --tokenizer-downsample 2).
Run from ``egs/vi/audiotok_125``::

    python3 audiotok/extract_tokens.py \\
      --checkpoint audiotok/exp_stage3/epoch-20.pt \\
      --bpe-model data/lang_bpe_2000/bpe.model \\
      --causal 1 --chunk-size 32 --left-context-frames 256 \\
      --use-audio-tokenizer 1 \\
      --cuts data/fbank/vi_cuts_test_s1.jsonl.gz \\
      --output audiotok/exp_stage3/tokens_test.jsonl
"""

import argparse
import json
import logging
import math
from pathlib import Path

import torch
from decode_stream import DecodeStream
from lhotse import load_manifest_lazy
from streaming_decode import get_init_states
from torch import nn
from train import add_model_arguments, get_model, get_params

from icefall.checkpoint import load_checkpoint
from icefall.utils import AttributeDict, make_pad_mask

LOG_EPS = math.log(1e-10)


def get_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--cuts",
        type=str,
        default="data/fbank/vi_cuts_test_s1.jsonl.gz",
    )
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--bpe-model", type=str, default="data/lang_bpe_2000/bpe.model")
    parser.add_argument("--max-utts", type=int, default=0, help="0 means all")
    parser.add_argument("--context-size", type=int, default=2)
    add_model_arguments(parser)
    return parser


def _fbank(samples: torch.Tensor, device: torch.device) -> torch.Tensor:
    # Only needed for cuts without precomputed features.
    from kaldifeat import Fbank, FbankOptions

    opts = FbankOptions()
    opts.device = device
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = 16000
    opts.mel_opts.num_bins = 80
    return Fbank(opts)(samples.to(device))


def _features_for_cut(cut, device: torch.device) -> torch.Tensor:
    if cut.has_features:
        feats = torch.from_numpy(cut.load_features())
        return feats.to(device)
    import numpy as np

    audio = cut.load_audio()
    assert audio.shape[0] == 1
    samples = torch.from_numpy(np.asarray(audio, dtype=np.float32)).squeeze(0)
    return _fbank(samples, device)


@torch.no_grad()
def extract_one(
    model: nn.Module,
    features: torch.Tensor,
    params: AttributeDict,
    device: torch.device,
) -> list:
    """Chunk the features and return FSQ indexes for the whole utterance."""
    chunk_size = int(params.chunk_size[0] if isinstance(params.chunk_size, (list, tuple)) else params.chunk_size)
    # add_model_arguments stores chunk-size as a string. get_encoder_model parses it.
    # Here we need the single streaming chunk the model was built with.
    chunk_size = model.encoder.chunk_size[0]
    left_context_len = model.encoder.left_context_frames[0]

    stream_params = AttributeDict()
    stream_params.decoding_method = "greedy_search"
    stream_params.context_size = params.context_size
    stream_params.blank_id = 0
    stream = DecodeStream(
        params=stream_params,
        cut_id="utt",
        initial_states=[],
        device=device,
    )
    stream.set_features(features, tail_pad_len=30)

    states = get_init_states(model=model, batch_size=1, device=device)
    tok_states = model.audio_tokenizer.get_init_state(1, device)
    pieces = []
    while not stream.done:
        feat, feat_len = stream.get_feature_frames(chunk_size * 2)
        feat = feat.unsqueeze(0)
        feat_len_t = torch.tensor([feat_len], device=device)
        tail_length = chunk_size * 2 + stream.pad_length
        if feat.size(1) < tail_length:
            pad_length = tail_length - feat.size(1)
            feat_len_t = feat_len_t + pad_length
            feat = torch.nn.functional.pad(
                feat, (0, 0, 0, pad_length), value=LOG_EPS
            )

        cached_embed_left_pad = states[-2]
        x, x_lens, new_cached_embed_left_pad = model.encoder_embed.streaming_forward(
            x=feat,
            x_lens=feat_len_t,
            cached_left_pad=cached_embed_left_pad,
        )
        src_key_padding_mask = make_pad_mask(x_lens)
        processed_mask = torch.arange(left_context_len, device=device).expand(
            x.size(0), left_context_len
        )
        processed_lens = states[-1]
        processed_mask = (processed_lens.unsqueeze(1) <= processed_mask).flip(1)
        new_processed_lens = processed_lens + x_lens
        src_key_padding_mask = torch.cat([processed_mask, src_key_padding_mask], dim=1)
        x = x.permute(1, 0, 2)
        encoder_out, encoder_out_lens, new_encoder_states = model.encoder.streaming_forward(
            x=x,
            x_lens=x_lens,
            states=states[:-2],
            src_key_padding_mask=src_key_padding_mask,
        )
        encoder_out = encoder_out.permute(1, 0, 2)
        encoder_out, indexes, tok_states = model.audio_tokenizer.streaming_forward(
            encoder_out, encoder_out_lens, tok_states
        )
        n = int(model.audio_tokenizer.token_lens(encoder_out_lens)[0])
        pieces.append(indexes[0, :n].to(torch.int64).cpu().tolist())
        states = new_encoder_states + [new_cached_embed_left_pad, new_processed_lens]
    # Streaming pads the tail (tail_pad_len plus a whole last chunk); keep only the
    # tokens that cover real frames: T25 = ((F - 7) // 2 + 1) // 2 encoder frames.
    t25 = ((features.size(0) - 7) // 2 + 1) // 2
    n_real = int(model.audio_tokenizer.token_lens(torch.tensor([t25]))[0])
    return [i for part in pieces for i in part][:n_real]


def main():
    args = get_parser().parse_args()
    params = get_params()
    params.update(vars(args))
    if not params.use_audio_tokenizer:
        raise SystemExit("extract_tokens.py requires --use-audio-tokenizer 1")
    if not params.causal:
        raise SystemExit("extract_tokens.py requires --causal 1 (streaming)")

    # Streaming export/decode uses one chunk size. A training list is not valid here.
    chunk = str(params.chunk_size).split(",")
    if len(chunk) != 1 or chunk[0].strip() == "-1":
        raise SystemExit("--chunk-size must be a single positive value, e.g. 32")
    left = str(params.left_context_frames).split(",")
    if len(left) != 1 or left[0].strip() == "-1":
        raise SystemExit("--left-context-frames must be a single positive value")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # vocab size is unused by the tokenizer path but AsrModel still builds the joiner.
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor()
    sp.load(params.bpe_model)
    params.blank_id = sp.piece_to_id("<blk>")
    params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    params.vocab_size = sp.get_piece_size()

    model = get_model(params)
    load_checkpoint(params.checkpoint, model, strict=False)
    model.to(device)
    model.eval()
    if model.audio_tokenizer is None:
        raise SystemExit("checkpoint model has no audio_tokenizer")

    cuts = load_manifest_lazy(params.cuts)
    out_path = Path(params.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w") as f:
        for cut in cuts:
            indexes = extract_one(model, _features_for_cut(cut, device), params, device)
            f.write(json.dumps({"id": cut.id, "indexes": indexes}) + "\n")
            n += 1
            if n % 50 == 0:
                logging.info(f"extracted {n}")
            if params.max_utts and n >= params.max_utts:
                break
    logging.info(f"Wrote {n} utterances to {out_path}")


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
    )
    main()
