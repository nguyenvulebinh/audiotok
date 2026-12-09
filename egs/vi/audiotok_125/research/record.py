#!/usr/bin/env python3
"""Append one results.tsv row for a finished job. READ-ONLY for the research agent.

  python3 research/record.py <job-id> --status keep|discard|crash|invalid|reference \
      [--description "..."] [--wer 12.34]

Reads the job JSON and <run-dir>/summary.txt (the last block, i.e. the last
evaluated epoch for L3/EVAL). Refuses to record a job twice.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import campaign as K  # noqa: E402

STATUSES = ("keep", "discard", "crash", "invalid", "reference")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--status", required=True, choices=STATUSES)
    p.add_argument("--description", default="")
    p.add_argument("--wer", default="", help="Override dev_wer (e.g. a median over seeds).")
    a = p.parse_args()

    job = K.find_job(a.job)
    if job is None:
        raise SystemExit(f"unknown job {a.job}")
    if a.job in K.recorded_job_ids():
        raise SystemExit(f"{a.job} is already in results.tsv")
    s = K.summary_of(Path(job.get("run_dir", K.RUNS_DIR / a.job)))
    wer = a.wer or s.get("dev_wer", "0.00")
    if a.status == "crash":
        wer = "0.00"
    gap = s.get("gap_closed") or s.get("delta_vs_b0") or s.get("delta_vs_target25") or "n/a"
    try:
        mem = f"{float(s.get('peak_vram_mb', '0')) / 1024:.1f}"
    except ValueError:
        mem = "0.0"
    desc = a.description or job.get("desc", "")
    if job["kind"] in ("L3", "EVAL") and s.get("epoch"):
        desc = f"{desc} (epoch {s['epoch']})"
    row = [a.job, job["kind"], (job.get("sha") or "-")[:9], job.get("parent") or "-", wer, gap,
           s.get("bitrate_bps", "n/a"), s.get("perplexity", "n/a"), mem, a.status,
           desc.replace("\t", " ")]
    if not K.RESULTS_TSV.exists():
        K.RESULTS_TSV.write_text(K.RESULTS_HEADER + "\n")
    with open(K.RESULTS_TSV, "a") as f:
        f.write("\t".join(row) + "\n")
    print("\t".join(row))


if __name__ == "__main__":
    main()
