#!/usr/bin/env python3
"""Turn Vietnamese NeMo JSONL manifests into Lhotse recordings and supervisions.

Each ``text`` field is ``language Vietnamese<asr_text>`` plus a lowercase
transcript. The gipformer1.5 BPE is uppercase and only knows letters, so the
prefix is stripped, the remainder is uppercased, and utterances are **dropped**
when they still contain anything the BPE cannot represent:

* an angle-bracket tag such as the upstream ``<unk>`` placeholder for an
  unintelligible span (a ``<...>`` tag means drop the whole utterance), or
* any residual character that encodes to the BPE ``<unk>`` id (stray digits,
  punctuation, foreign letters).

Cleaning and the drop decision happen before the wav header is read, so dropped
lines cost no audio I/O.

One run can process several sources. Each source is ``PREFIX:SPLIT=FILE.jsonl``
and produces ``{PREFIX}_{recordings,supervisions}_{SPLIT}.jsonl.gz``. Reading the
wav headers (the slow part) is spread over a process pool, with a
count/total/ETA log.

Example::

  python3 local/prepare_manifests.py \\
    --output-dir data/manifests \\
    --bpe-model data/lang_bpe_2000/bpe.model \\
    --source vi:train_s1=/path/to/train_s1.jsonl \\
    --source vi:test_s1=/path/to/test_s1.jsonl
"""

import argparse
import json
import logging
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import sentencepiece as spm
from lhotse import Recording, RecordingSet, SupervisionSegment, SupervisionSet

TEXT_MARK = "<asr_text>"
TAG_RE = re.compile(r"<[^>]*>")
WS_RE = re.compile(r"\s+")


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        metavar="PREFIX:SPLIT=FILE",
        required=True,
        help="A source as PREFIX:SPLIT=path/to/file.jsonl. Repeatable.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/manifests"),
        help="Where to write {prefix}_recordings_*.jsonl.gz and supervisions.",
    )
    parser.add_argument(
        "--bpe-model",
        type=str,
        default="data/lang_bpe_2000/bpe.model",
        help="SentencePiece model used to drop utterances whose cleaned text "
        "still contains characters the BPE cannot represent.",
    )
    parser.add_argument(
        "--num-jobs",
        type=int,
        default=min(16, os.cpu_count() or 1),
        help="Processes used to read wav headers.",
    )
    return parser.parse_args()


def _utt_id(prefix: str, split: str, audio_path: str) -> str:
    name = Path(audio_path).name
    for suffix in (".wav.wav", ".wav"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return f"{prefix}_{split}_{name}"


def _clean_transcript(text: str, sp: spm.SentencePieceProcessor) -> Optional[str]:
    """Return the cleaned uppercase transcript, or ``None`` if it must be dropped."""
    if TEXT_MARK not in text:
        raise ValueError(f"text has no {TEXT_MARK!r} prefix: {text[:80]!r}")
    transcript = text.split(TEXT_MARK, 1)[1].strip()
    # A <...> tag (e.g. the <unk> placeholder for an unintelligible span) means
    # the whole utterance is dropped.
    if TAG_RE.search(transcript):
        return None
    transcript = WS_RE.sub(" ", transcript).strip().upper()
    if not transcript:
        return None
    # Drop anything the BPE cannot represent (stray digits, punctuation,
    # foreign letters) so no <unk> target survives.
    if sp.unk_id() in sp.encode(transcript, out_type=int):
        return None
    return transcript


def _process_record(
    task: Tuple[str, str, str, float]
) -> Tuple[Recording, SupervisionSegment]:
    utt_id, audio_path, transcript, duration = task
    recording = Recording.from_file(audio_path, recording_id=utt_id)
    dur = float(duration)
    if dur <= 0 or dur > recording.duration + 0.05:
        dur = recording.duration
    supervision = SupervisionSegment(
        id=utt_id,
        recording_id=utt_id,
        start=0.0,
        duration=dur,
        channel=0,
        text=transcript,
        language="Vietnamese",
    )
    return recording, supervision


def _read_tasks(
    jsonl_path: Path,
    prefix: str,
    split: str,
    sp: spm.SentencePieceProcessor,
) -> Tuple[List[Tuple], int, int, int]:
    tasks = []
    seen = set()
    total = 0
    dropped = 0
    duplicates = 0
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            obj = json.loads(line)
            transcript = _clean_transcript(obj["text"], sp)
            if transcript is None:
                dropped += 1
                continue
            utt_id = _utt_id(prefix, split, obj["audio"])
            # The same wav stem can be listed twice. One id must own one
            # recording and one supervision, or the trainer's batch check fails.
            if utt_id in seen:
                duplicates += 1
                continue
            seen.add(utt_id)
            tasks.append((utt_id, obj["audio"], transcript, obj["duration"]))
    return tasks, total, dropped, duplicates


def prepare_split(
    jsonl_path: Path,
    prefix: str,
    split: str,
    output_dir: Path,
    sp: spm.SentencePieceProcessor,
    num_jobs: int,
) -> None:
    tasks, total, dropped, duplicates = _read_tasks(jsonl_path, prefix, split, sp)
    kept = len(tasks)
    logging.info(
        f"{prefix}/{split}: {total} lines, dropped {dropped} "
        f"({100*dropped/total:.1f}% unrepresentable), "
        f"skipped {duplicates} duplicate ids, {kept} to read "
        f"(num_jobs={num_jobs})"
    )

    recordings = []
    supervisions = []
    start = time.monotonic()
    chunksize = max(1, min(256, kept // (num_jobs * 8) or 1))
    with ProcessPoolExecutor(max_workers=num_jobs) as ex:
        for i, (recording, supervision) in enumerate(
            ex.map(_process_record, tasks, chunksize=chunksize), start=1
        ):
            recordings.append(recording)
            supervisions.append(supervision)
            if i % 2000 == 0 or i == kept:
                elapsed = time.monotonic() - start
                rate = i / elapsed if elapsed > 0 else 0.0
                eta = (kept - i) / rate if rate > 0 else 0.0
                pct = 100.0 * i / kept if kept else 100.0
                logging.info(
                    f"{prefix}/{split}: {i}/{kept} ({pct:.1f}%), "
                    f"{rate:.1f} utt/s, ETA {eta/60:.1f} min"
                )

    rec_path = output_dir / f"{prefix}_recordings_{split}.jsonl.gz"
    sup_path = output_dir / f"{prefix}_supervisions_{split}.jsonl.gz"
    RecordingSet.from_recordings(recordings).to_file(rec_path)
    SupervisionSet.from_segments(supervisions).to_file(sup_path)
    logging.info(f"{prefix}/{split}: wrote {len(recordings)} recordings to {rec_path}")


def _parse_source(spec: str) -> Tuple[str, str, Path]:
    if ":" not in spec or "=" not in spec:
        raise ValueError(f"--source must be PREFIX:SPLIT=FILE, got {spec!r}")
    key, file_path = spec.split("=", 1)
    prefix, split = key.split(":", 1)
    prefix, split, file_path = prefix.strip(), split.strip(), file_path.strip()
    if not prefix or not split or not file_path:
        raise ValueError(f"--source must be PREFIX:SPLIT=FILE, got {spec!r}")
    return prefix, split, Path(file_path)


def main():
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sp = spm.SentencePieceProcessor()
    sp.load(args.bpe_model)

    for spec in args.sources:
        prefix, split, jsonl_path = _parse_source(spec)
        rec_path = args.output_dir / f"{prefix}_recordings_{split}.jsonl.gz"
        if rec_path.is_file():
            logging.info(f"{prefix}/{split}: {rec_path} already exists, skipping")
            continue
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"{prefix}/{split}: {jsonl_path} does not exist")
        prepare_split(jsonl_path, prefix, split, args.output_dir, sp, args.num_jobs)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
    )
    main()
