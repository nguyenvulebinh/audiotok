#!/usr/bin/env python3
"""Compute fbank features for the manifests written by prepare_manifests.py.

Every ``{prefix}_recordings_{split}.jsonl.gz`` found in the source directory is
processed. A split without a recordings file is skipped (so written-form, which
has no test split, yields train only). Train cuts are optionally speed-perturbed
(0.9 and 1.1), matching the LibriSpeech zipformer fbank step. Output lives in
data/fbank.
"""

import argparse
import logging
import os
from pathlib import Path

import sentencepiece as spm
import torch
from lhotse import CutSet, Fbank, FbankConfig, LilcomChunkyWriter, load_manifest

from icefall.utils import get_executor, str2bool

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--bpe-model",
        type=str,
        default="data/lang_bpe_2000/bpe.model",
        help="SentencePiece model used to drop utterances that are too short "
        "for the transducer (T < number of tokens). Empty disables the filter.",
    )
    parser.add_argument(
        "--perturb-speed",
        type=str2bool,
        default=True,
        help="Perturb train speed by 0.9 and 1.1.",
    )
    parser.add_argument(
        "--train-splits",
        nargs="+",
        default=["train_s1", "train_s2", "train_s3", "train_s4"],
        help="Split names treated as training (speed-perturbed and "
        "token-filtered). Everything else is treated as dev/test.",
    )
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=Path("data/manifests"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/fbank"),
    )
    return parser.parse_args()


def _keep_cut(c, sp) -> bool:
    if c.duration < 1.0 or c.duration > 20.0:
        return False
    num_frames = c.num_frames if c.num_frames is not None else c.duration * 100
    # zipformer conv subsampling: ((num_frames - 7) // 2 + 1) // 2
    num_encoder_frames = ((num_frames - 7) // 2 + 1) // 2
    tokens = sp.encode(c.supervisions[0].text, out_type=str)
    return num_encoder_frames >= len(tokens)


def compute_fbank(args):
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    num_jobs = min(16, os.cpu_count() or 1)
    extractor = Fbank(FbankConfig(num_mel_bins=80))

    sp = None
    if args.bpe_model:
        logging.info(f"Loading {args.bpe_model}")
        sp = spm.SentencePieceProcessor()
        sp.load(args.bpe_model)

    # Discover every (prefix, split) that prepare_manifests.py wrote recordings for.
    pairs = []
    for recordings_path in sorted(args.src_dir.glob("*_recordings_*.jsonl.gz")):
        stem = recordings_path.name[: -len(".jsonl.gz")]
        prefix, part = stem.split("_recordings_", 1)
        pairs.append((prefix, part))
    if not pairs:
        raise FileNotFoundError(
            f"No *_recordings_*.jsonl.gz under {args.src_dir}; run stage 1 first."
        )
    logging.info(f"Found {len(pairs)} (prefix, split) pairs: {pairs}")
    train_splits = set(args.train_splits)

    with get_executor() as ex:
        for prefix, part in pairs:
            cuts_name = f"{prefix}_cuts_{part}.jsonl.gz"
            cuts_path = output_dir / cuts_name
            if cuts_path.is_file():
                logging.info(f"{cuts_path} already exists - skipping")
                continue
            recordings_path = args.src_dir / f"{prefix}_recordings_{part}.jsonl.gz"
            supervisions_path = args.src_dir / f"{prefix}_supervisions_{part}.jsonl.gz"
            assert recordings_path.is_file(), recordings_path
            assert supervisions_path.is_file(), supervisions_path
            logging.info(f"Processing {prefix}/{part}")
            cut_set = CutSet.from_manifests(
                recordings=load_manifest(recordings_path),
                supervisions=load_manifest(supervisions_path),
            )
            if part in train_splits:
                if sp is not None:
                    before = len(cut_set)
                    cut_set = cut_set.filter(lambda c: _keep_cut(c, sp))
                    logging.info(
                        f"{prefix}/{part} filter kept {len(cut_set)} / {before}"
                    )
                if args.perturb_speed:
                    logging.info("Speed perturb 0.9 and 1.1")
                    cut_set = (
                        cut_set
                        + cut_set.perturb_speed(0.9)
                        + cut_set.perturb_speed(1.1)
                    )
            cut_set = cut_set.compute_and_store_features(
                extractor=extractor,
                storage_path=f"{output_dir}/{prefix}_feats_{part}",
                num_jobs=num_jobs if ex is None else 80,
                executor=ex,
                storage_type=LilcomChunkyWriter,
            )
            cut_set.to_file(cuts_path)
            logging.info(f"Saved {cuts_path}")


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
    )
    compute_fbank(get_args())
