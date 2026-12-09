#!/usr/bin/env python3
"""GPU job scheduler for the audiotok_125 campaign. READ-ONLY for the research agent.

Polls research/state/queue/pending, starts the highest-priority job when enough
GPUs of the pool (prepare_research.GPUS) are free, and moves finished jobs to
done/ (exit 0) or failed/. Strict priority order: if the first pending job does
not fit, nothing behind it starts, so multi-GPU (L3) jobs are not starved.

A GPU counts as free when no campaign job holds it and nvidia-smi reports at
least MIN_FREE_GB free memory (other users' jobs may occupy it). It never
touches other GPUs or other processes.

Single instance (flock on state/scheduler.lock). Jobs run in their own session,
so restarting the scheduler does not kill them; running jobs are re-adopted from
state/queue/running/*.json (pid + <run-dir>/exit_code). With state/STOP present
it starts nothing new and exits once no job is running.

  nohup python3 research/scheduler.py >> research/state/scheduler.out 2>&1 &
  python3 research/scheduler.py --gpus 0,1 --no-gpu-check --poll 1   # tests
"""

import argparse
import fcntl
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import campaign as K  # noqa: E402
import prepare_research as C  # noqa: E402

CHILDREN = {}  # pid -> Popen (reaped with poll())


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--poll", type=float, default=30.0)
    p.add_argument("--gpus", default="", help="Override the GPU pool (tests).")
    p.add_argument("--no-gpu-check", action="store_true", help="Skip nvidia-smi free-memory check.")
    p.add_argument("--once", action="store_true", help="One scheduling pass, then exit.")
    return p


def setup_logging() -> None:
    K.ensure_dirs()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = logging.FileHandler(K.STATE_DIR / "scheduler.log")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)


def alive(pid: int) -> bool:
    proc = CHILDREN.get(pid)
    if proc is not None:
        if proc.poll() is None:
            return True
        CHILDREN.pop(pid, None)
        return False
    return K.pid_alive(pid)


def move(job: dict, state: str) -> dict:
    src = Path(job.pop("_path"))
    dst = K.QUEUE_DIR / state / src.name
    K.write_json(dst, job)
    if src != dst and src.exists():
        src.unlink()
    job["_path"] = str(dst)
    return job


def finish(job: dict, code: int, note: str = "") -> None:
    job["ended"] = time.time()
    job["exit_code"] = code
    if note:
        job["note"] = note
    state = "done" if code == 0 else "failed"
    move(job, state)
    mins = (job["ended"] - job.get("started", job["ended"])) / 60
    logging.info(f"{state}: {job['id']} exit={code} after {mins:.1f} min {note}")


def check_running() -> None:
    now = time.time()
    for job in K.jobs("running"):
        pid = int(job.get("pid", 0))
        run_dir = Path(job.get("run_dir", K.RUNS_DIR / job["id"]))
        ec_file = run_dir / "exit_code"
        is_alive = pid > 0 and alive(pid)
        if not is_alive:
            if job.get("timed_out"):
                finish(job, 124, "timeout")
            elif ec_file.exists():
                try:
                    code = int(ec_file.read_text().strip() or "1")
                except ValueError:
                    code = 1
                finish(job, code)
            else:
                finish(job, 1, "process died without exit_code")
            continue
        limit = K.timeout_minutes(job) * 60
        if now - job.get("started", now) > limit:
            if not job.get("timed_out"):
                logging.warning(f"timeout: {job['id']} after {limit / 60:.0f} min, SIGTERM")
                job["timed_out"] = True
                job["kill_sent"] = now
                sig = signal.SIGTERM
            elif now - job.get("kill_sent", now) > 60:
                sig = signal.SIGKILL
            else:
                continue
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass
            path = job.pop("_path")
            K.write_json(Path(path), job)
            job["_path"] = path


def launch(job: dict, gpus) -> None:
    run_dir = K.RUNS_DIR / job["id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "exit_code").unlink(missing_ok=True)
    job["started"] = time.time()
    job["gpus_assigned"] = list(gpus)
    job["run_dir"] = str(run_dir)
    job = move(job, "running")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    log = open(run_dir / "run.log", "ab")
    proc = subprocess.Popen(
        ["bash", str(K.RESEARCH_DIR / "run_job.sh"), job["_path"]],
        cwd=K.RECIPE_DIR,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    log.close()
    CHILDREN[proc.pid] = proc
    job["pid"] = proc.pid
    path = job.pop("_path")
    K.write_json(Path(path), job)
    logging.info(f"start: {job['id']} kind={job['kind']} gpus={gpus} pid={proc.pid} prio={job.get('priority', 0)}")


def schedule(pool, gpu_check: bool) -> None:
    running = K.jobs("running")
    held = {g for j in running for g in j.get("gpus_assigned", [])}
    free_mem = K.gpu_free_gb() if gpu_check else {}
    available = []
    status = {}
    for g in pool:
        holder = next((j["id"] for j in running if g in j.get("gpus_assigned", [])), None)
        external = gpu_check and free_mem.get(g, 0.0) < C.MIN_FREE_GB and holder is None
        status[str(g)] = {"job": holder, "free_gb": round(free_mem.get(g, -1.0), 1),
                          "external_busy": bool(external)}
        if g not in held and not external:
            available.append(g)
    K.write_json(K.STATE_DIR / "gpus.json", {
        "updated": time.time(), "scheduler_pid": os.getpid(), "pool": list(pool),
        "available": available, "gpus": status,
    })
    if (K.STATE_DIR / "STOP").exists():
        return
    pending = sorted(K.jobs("pending"), key=lambda j: (-int(j.get("priority", 0)), j.get("created", 0)))
    for job in pending:
        need = int(job.get("gpus", 1))
        if need > len(pool):
            logging.error(f"{job['id']} needs {need} GPUs > pool {len(pool)}; failing it")
            finish(job, 2, "needs more GPUs than the pool")
            continue
        if need > len(available):
            break
        take, available = available[:need], available[need:]
        launch(job, take)


def main():
    args = get_parser().parse_args()
    setup_logging()
    lock = open(K.STATE_DIR / "scheduler.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("scheduler already running", file=sys.stderr)
        sys.exit(0)
    (K.STATE_DIR / "scheduler.pid").write_text(str(os.getpid()))
    pool = [int(g) for g in args.gpus.split(",")] if args.gpus else list(C.GPUS)
    logging.info(f"scheduler up: pid={os.getpid()} pool={pool} gpu_check={not args.no_gpu_check}")
    while True:
        try:
            check_running()
            schedule(pool, not args.no_gpu_check)
        except Exception as e:  # keep the daemon alive; log and retry next poll
            logging.exception(f"scheduler error: {e}")
        if args.once:
            break
        if (K.STATE_DIR / "STOP").exists() and not K.jobs("running"):
            logging.info("STOP present and nothing running: exiting")
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
