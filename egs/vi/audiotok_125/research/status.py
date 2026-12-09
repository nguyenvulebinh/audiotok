#!/usr/bin/env python3
"""Campaign digest for the research agent and the wake-up logic. READ-ONLY for the agent.

  python3 research/status.py                 # digest (read this at the start of every tick)
  python3 research/status.py --needs-agent   # exit 0 if a tick is worth running (prints why)
  python3 research/status.py --snooze-min 60 # agent: no queue-refill wake for 60 min
                                             # (finished jobs / phase changes still wake)

"Unrecorded" jobs are done/failed jobs whose id is not yet in research/results.tsv:
the agent must record each of them (keep / discard / crash / invalid / reference).
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import campaign as K  # noqa: E402
import prepare_research as C  # noqa: E402

HEARTBEAT_HOURS = 2.0


def read_float(path: Path):
    try:
        return float(path.read_text().strip())
    except Exception:
        return None


def fmt_age(ts):
    if ts is None:
        return "never"
    m = (time.time() - ts) / 60
    return f"{m:.0f} min ago" if m < 120 else f"{m / 60:.1f} h ago"


def unrecorded():
    rec = K.recorded_job_ids()
    out = []
    for s in ("done", "failed"):
        for j in K.jobs(s):
            if j["id"] not in rec:
                j["_state"] = s
                out.append(j)
    return sorted(out, key=lambda j: j.get("ended", 0))


def free_gpus():
    g = K.STATE_DIR / "gpus.json"
    if not g.exists():
        return len(C.GPUS)
    try:
        return len(K.read_json(g).get("available", []))
    except Exception:
        return len(C.GPUS)


def scheduler_state():
    pid = read_float(K.STATE_DIR / "scheduler.pid")
    if pid and K.pid_alive(int(pid)):
        g = K.STATE_DIR / "gpus.json"
        beat = K.read_json(g).get("updated") if g.exists() else None
        return f"running pid {int(pid)} (heartbeat {fmt_age(beat)})", True
    return "NOT running", False


def needs_agent():
    phase = K.current_phase()
    if phase == "NOT_STARTED":
        return False, "campaign not started (no state/START)"
    if (K.STATE_DIR / "STOP").exists():
        return False, "STOP present"
    if phase == "DONE":
        if (K.RESEARCH_DIR / "REPORT.md").exists():
            return False, "campaign done and REPORT.md written"
        return True, "campaign deadline passed: write REPORT.md"
    reasons = []
    u = unrecorded()
    if u:
        reasons.append(f"{len(u)} unrecorded finished job(s)")
    last_phase = (K.STATE_DIR / "last_phase").read_text().strip() if (K.STATE_DIR / "last_phase").exists() else ""
    if last_phase != phase:
        reasons.append(f"phase {last_phase or 'none'} -> {phase}")
    snooze = read_float(K.STATE_DIR / "next_wake_after") or 0
    pending = len(K.jobs("pending"))
    if pending < free_gpus() + 2 and phase != "WRAP" and time.time() >= snooze:
        reasons.append(f"queue low ({pending} pending, {free_gpus()} free GPUs)")
    last = read_float(K.STATE_DIR / "last_tick")
    if last is None or time.time() - last > HEARTBEAT_HOURS * 3600:
        reasons.append("heartbeat")
    return (bool(reasons), "; ".join(reasons) or "nothing to do")


def digest() -> str:
    now = time.time()
    L = []
    phase = K.current_phase()
    h = K.elapsed_hours()
    L.append(f"== audiotok_125 campaign status {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if h is None:
        L.append("phase: NOT_STARTED (no research/state/START)")
    else:
        end = K.phase_end_hours(phase)
        left = f", {end - h:.1f} h left in phase (ends at {end} h)" if end is not None else ""
        deadline = time.strftime("%Y-%m-%d %H:%M", time.localtime(K.campaign_start() + C.CAMPAIGN_HOURS * 3600))
        L.append(f"phase: {phase}  elapsed {h:.1f} h / {C.CAMPAIGN_HOURS} h{left}; deadline {deadline}")
    sched, _ = scheduler_state()
    L.append(f"scheduler: {sched}; STOP: {'yes' if (K.STATE_DIR / 'STOP').exists() else 'no'}")
    g = K.STATE_DIR / "gpus.json"
    if g.exists():
        gj = K.read_json(g)
        parts = []
        for k, v in gj.get("gpus", {}).items():
            if v.get("job"):
                parts.append(f"{k}:{v['job']}")
            elif v.get("cooling_until") and v["cooling_until"] > now:
                parts.append(f"{k}:cooling({(v['cooling_until'] - now) / 60:.0f}min)")
            elif v.get("external_busy"):
                parts.append(f"{k}:busy-external({v.get('free_gb')}GB free)")
            else:
                parts.append(f"{k}:free({v.get('free_gb')}GB)")
        L.append("gpus: " + "  ".join(parts))
    counts = {s: len(K.jobs(s)) for s in K.QUEUE_STATES}
    L.append("queue: " + ", ".join(f"{s} {n}" for s, n in counts.items()))
    for j in K.jobs("running"):
        mins = (now - j.get("started", now)) / 60
        L.append(f"  running {j['id']} {j['kind']} gpus={j.get('gpus_assigned')} {mins:.0f}/{K.timeout_minutes(j):.0f} min  {j.get('desc', '')}")
    for j in sorted(K.jobs("pending"), key=lambda j: (-int(j.get("priority", 0)), j.get("created", 0))):
        retry = f" oom-retries={j['oom_retries']}" if j.get("oom_retries") else ""
        L.append(f"  pending {j['id']} {j['kind']} prio={j.get('priority', 0)} needs {K.mem_need_gb(j):.0f}GB{retry}  {j.get('desc', '')}")
    u = unrecorded()
    L.append(f"unrecorded finished jobs: {len(u)}" + (" (record each in results.tsv)" if u else ""))
    for j in u:
        run_dir = Path(j.get("run_dir", K.RUNS_DIR / j["id"]))
        s = K.summary_of(run_dir)
        keys = ["dev_wer", "gates", "bitrate_bps", "perplexity", "utilization", "gap_closed",
                "delta_vs_b0", "delta_vs_target25", "epoch", "train_seconds", "peak_vram_mb"]
        summ = "  ".join(f"{k}={s[k]}" for k in keys if k in s) or "no summary"
        L.append(f"  [{j['_state']} exit={j.get('exit_code')}{' ' + j['note'] if j.get('note') else ''}] "
                 f"{j['id']} {j['kind']} parent={j.get('parent') or '-'} sha={j.get('sha', '')[:9]}  {j.get('desc', '')}")
        L.append(f"      {summ}")
        L.append(f"      extra: {j.get('extra', '')}")
        if j["_state"] == "failed":
            log = run_dir / "run.log"
            tail = log.read_text(errors="replace").splitlines()[-3:] if log.exists() else []
            for t in tail:
                L.append(f"      | {t[:200]}")
    rows = K.results_rows()
    best = {}
    for r in rows:
        if r.get("status") != "keep":
            continue
        try:
            w = float(r["dev_wer"])
        except (KeyError, ValueError):
            continue
        lvl = r.get("level", "?")
        if lvl not in best or w < best[lvl][0]:
            best[lvl] = (w, r["job"], r.get("description", ""))
    L.append("best kept per level: " + ("; ".join(f"{k} {v[0]:.2f} {v[1]}" for k, v in sorted(best.items())) or "none yet"))
    refs = [f"{r['job']} {r['dev_wer']}" for r in rows if r.get("status") == "reference"]
    L.append("references: " + ", ".join(refs))
    L.append(
        "constants: "
        f"PROXY_BATCHES={C.PROXY_BATCHES} L2_BATCHES={C.L2_BATCHES} NOISE_MARGIN_WER={C.NOISE_MARGIN_WER} "
        f"L2_NOISE_MARGIN={C.L2_NOISE_MARGIN} B0_WER={C.B0_WER} R25_PROXY_WER={C.R25_PROXY_WER} "
        f"B0_L2_WER={C.B0_L2_WER} TARGET25_CURVE={C.TARGET25_CURVE}"
    )
    du = shutil.disk_usage(K.RESEARCH_DIR)
    L.append(f"disk free: {du.free / 2**30:.0f} GB; results rows: {len(rows)}")
    L.append(f"agent: last tick {fmt_age(read_float(K.STATE_DIR / 'last_tick'))}; "
             f"snooze until {time.strftime('%H:%M', time.localtime(read_float(K.STATE_DIR / 'next_wake_after') or 0)) if (read_float(K.STATE_DIR / 'next_wake_after') or 0) > now else '-'}")
    need, why = needs_agent()
    L.append(f"needs-agent: {need} ({why})")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--needs-agent", action="store_true")
    p.add_argument("--snooze-min", type=float, default=None)
    a = p.parse_args()
    K.ensure_dirs()
    if a.snooze_min is not None:
        (K.STATE_DIR / "next_wake_after").write_text(str(time.time() + 60 * a.snooze_min))
        print(f"snoozed queue-refill wakes for {a.snooze_min:.0f} min")
        return
    if a.needs_agent:
        need, why = needs_agent()
        print(why)
        sys.exit(0 if need else 1)
    print(digest())


if __name__ == "__main__":
    main()
