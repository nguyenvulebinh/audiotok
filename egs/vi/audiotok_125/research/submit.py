#!/usr/bin/env python3
"""Queue one experiment for the scheduler. READ-ONLY for the research agent.

Writes research/state/queue/pending/<job-id>.json and tags the code snapshot as
exp/<job-id> (git tag on --sha, default HEAD). Rejects jobs that would fail the
gates (bitrate cap, token rate, right context) before they use GPU time.

Examples (run from egs/vi/audiotok_125):
  python3 research/submit.py --kind L1 --desc "fsq 4x5" --extra "--fsq-levels 4,4,4,4,4"
  python3 research/submit.py --kind L1 --sha HEAD --seed 43 --desc "B0 seed 43"
  python3 research/submit.py --kind L2 --parent j0007-l1-fsq --desc "confirm j0007"
  python3 research/submit.py --kind L2 --parent j0001-l1-b0 --l2-mode s1s2s3 --desc "stage2 ablation"
  python3 research/submit.py --kind L2 --parent j0001-l1-b0 --l2-lr 0.009 --desc "l2 lr 0.009"
  python3 research/submit.py --kind L3 --desc "best chain" --extra "..." --s2-epochs 0
  python3 research/submit.py --kind EVAL --desc "TARGET25 curve" --skip-gates \
      --eval-exp-dir ../ASR/audiotok/exp_stage2 --eval-epochs 4,6,8,10,20 \
      --eval-flags "--tokenizer-downsample 1 --tokenizer-left-context 128"
  python3 research/submit.py --kind NOOP --seconds 5 --desc test
Prints the job id.
"""

import argparse
import math
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import campaign as K  # noqa: E402
import prepare_research as C  # noqa: E402


def get_parser():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--kind", required=True, choices=K.KINDS)
    p.add_argument("--desc", required=True, help="Short description (also the id slug).")
    p.add_argument("--sha", default="HEAD", help="Commit whose code the job runs.")
    p.add_argument("--extra", default="", help="Extra train/eval flags (tokenizer, lr, ...).")
    p.add_argument("--seed", type=int, default=C.PROXY_SEED)
    p.add_argument("--parent", default="", help="L2: the L1 job whose proxy-final.pt is the init.")
    p.add_argument("--priority", type=int, default=0, help="Higher runs first.")
    p.add_argument("--phase", default="", help="Defaults to the current campaign phase.")
    p.add_argument("--batches", type=int, default=0, help="Override the L1/L2 batch budget.")
    p.add_argument("--l2-mode", choices=["s1s3", "s1s2s3"], default="s1s3")
    p.add_argument("--l2-lr", type=float, default=C.L2_BASE_LR,
                   help="L2 full fine-tune base lr (a --base-lr in --extra is L1-only).")
    p.add_argument("--chunk-size", default=C.L2_CHUNK_SIZE, help="L2 training chunk list.")
    p.add_argument("--left-context-frames", default=C.L2_LEFT_CONTEXT_FRAMES)
    p.add_argument("--s1-epochs", type=int, default=C.L3_S1_EPOCHS)
    p.add_argument("--s2-epochs", type=int, default=C.L3_S2_EPOCHS)
    p.add_argument("--s3-epochs", type=int, default=C.L3_S3_EPOCHS)
    p.add_argument("--eval-exp-dir", default="")
    p.add_argument("--eval-epochs", default="")
    p.add_argument("--eval-flags", default="")
    p.add_argument("--seconds", type=int, default=5, help="NOOP sleep.")
    p.add_argument("--exit-code", type=int, default=0, help="NOOP exit code.")
    p.add_argument("--message", default="", help="NOOP: line printed to run.log (tests).")
    p.add_argument("--timeout-min", type=float, default=0.0)
    p.add_argument("--gpus", type=int, default=0, help="Override GPUs needed.")
    p.add_argument("--mem-gb", type=float, default=0.0,
                   help="Override GPU memory needed per GPU (default GPU_MEM_NEED_GB[kind]).")
    p.add_argument("--skip-gates", action="store_true", help="Reference jobs only.")
    p.add_argument("--no-tag", action="store_true")
    p.add_argument("--out", default="", help="Write the job JSON here instead of the queue.")
    return p


def flag_value(tokens, name, default=None):
    val = default
    for i, t in enumerate(tokens):
        if t == name and i + 1 < len(tokens):
            val = tokens[i + 1]
        elif t.startswith(name + "="):
            val = t.split("=", 1)[1]
    return val


def check_gates(extra: str) -> None:
    tok = shlex.split(extra)
    fsq = flag_value(tok, "--fsq-levels", "8,5,5,5")
    size = math.prod(int(v) for v in fsq.split(","))
    bitrate = C.bitrate_bps(size)
    if bitrate > C.BITRATE_CAP_BPS + 1e-6:
        raise SystemExit(f"gate: --fsq-levels {fsq} gives {bitrate:.1f} bit/s > {C.BITRATE_CAP_BPS}")
    ds = int(flag_value(tok, "--tokenizer-downsample", "2"))
    if ds != 2:
        raise SystemExit(f"gate: --tokenizer-downsample must stay 2 (got {ds})")
    rc = int(flag_value(tok, "--tokenizer-right-context", "0"))
    if rc != 0:
        raise SystemExit("gate: --tokenizer-right-context must stay 0")
    k = int(flag_value(tok, "--tokenizer-downsample-kernel", "2"))
    if k < ds:
        raise SystemExit(f"gate: --tokenizer-downsample-kernel {k} < downsample {ds}")
    for banned in ("--freeze-pretrained", "--causal", "--init-ckpt", "--exp-dir",
                   "--world-size", "--max-train-batches", "--seed"):
        if banned in tok:
            raise SystemExit(f"gate: {banned} is set by the harness, not by --extra")


def resolve_sha(sha: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{sha}^{{commit}}"], cwd=K.ICEFALL_ROOT, text=True
        ).strip()
    except subprocess.CalledProcessError:
        raise SystemExit(f"unknown commit {sha}")


def main():
    a = get_parser().parse_args()
    K.ensure_dirs()
    if a.kind in ("L1", "L2", "L3") and not a.skip_gates:
        check_gates(a.extra)

    params = {}
    gpus = 1
    if a.kind == "L1":
        params["batches"] = a.batches or C.PROXY_BATCHES
    elif a.kind == "L2":
        if not a.parent:
            raise SystemExit("L2 needs --parent <L1 job id>")
        parent = K.find_job(a.parent)
        if parent is None or parent["kind"] != "L1":
            raise SystemExit(f"--parent {a.parent} is not an L1 job")
        ckpt = K.RUNS_DIR / a.parent / "proxy-final.pt"
        if parent.get("_state") == "done" and not ckpt.exists():
            raise SystemExit(f"{ckpt} is missing (deleted by cleanup?)")
        params.update(
            batches=a.batches or C.L2_BATCHES,
            s2_batches=C.L2_S2_BATCHES,
            l2_mode=a.l2_mode,
            base_lr=a.l2_lr,
            chunk_size=a.chunk_size,
            left_context_frames=a.left_context_frames,
        )
    elif a.kind == "L3":
        gpus = C.L3_GPUS
        params.update(s1_epochs=a.s1_epochs, s2_epochs=a.s2_epochs, s3_epochs=a.s3_epochs,
                      eval_epochs=[e for e in C.L3_EVAL_EPOCHS if e <= a.s3_epochs] or [a.s3_epochs])
    elif a.kind == "EVAL":
        if not a.eval_exp_dir or not a.eval_epochs:
            raise SystemExit("EVAL needs --eval-exp-dir and --eval-epochs")
        params.update(exp_dir=a.eval_exp_dir, epochs=[int(e) for e in a.eval_epochs.split(",")],
                      eval_flags=a.eval_flags)
    elif a.kind == "NOOP":
        params.update(seconds=a.seconds, exit_code=a.exit_code, message=a.message)

    sha = "" if a.kind == "NOOP" else resolve_sha(a.sha)
    job_id = K.next_job_id(a.kind, a.desc)
    job = {
        "id": job_id,
        "kind": a.kind,
        "sha": sha,
        "extra": a.extra,
        "seed": a.seed,
        "parent": a.parent,
        "priority": a.priority,
        "gpus": a.gpus or gpus,
        "desc": a.desc,
        "phase": a.phase or K.current_phase(),
        "params": params,
        "skip_gates": a.skip_gates,
        "timeout_min": a.timeout_min,
        "mem_gb": a.mem_gb,
        "created": time.time(),
    }
    if sha and not a.no_tag:
        subprocess.run(["git", "tag", "-f", f"exp/{job_id}", sha], cwd=K.ICEFALL_ROOT,
                       check=True, capture_output=True)
    out = Path(a.out) if a.out else K.QUEUE_DIR / "pending" / f"{job_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    K.write_json(out, job)
    print(job_id)


if __name__ == "__main__":
    main()
