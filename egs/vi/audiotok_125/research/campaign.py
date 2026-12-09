"""Shared paths and helpers for the audiotok_125 campaign (queue, phases, results).

Used by submit.py, scheduler.py, status.py. READ-ONLY for the research agent.
State lives in research/state/ (gitignored); override with AUDIOTOK125_STATE_DIR
for tests.
"""

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import prepare_research as C

RESEARCH_DIR = Path(__file__).resolve().parent
RECIPE_DIR = RESEARCH_DIR.parent
ICEFALL_ROOT = RECIPE_DIR.parent.parent.parent
STATE_DIR = Path(os.environ.get("AUDIOTOK125_STATE_DIR", RESEARCH_DIR / "state"))
QUEUE_DIR = STATE_DIR / "queue"
QUEUE_STATES = ("pending", "running", "done", "failed")
RUNS_DIR = Path(os.environ.get("AUDIOTOK125_RUNS_DIR", RESEARCH_DIR / "runs"))
RESULTS_TSV = Path(os.environ.get("AUDIOTOK125_RESULTS", RESEARCH_DIR / "results.tsv"))
RESULTS_HEADER = (
    "job\tlevel\tcommit\tparent\tdev_wer\tgap_closed\tbitrate_bps\tperplexity"
    "\tmemory_gb\tstatus\tdescription"
)
KINDS = ("L1", "L2", "L3", "EVAL", "NOOP")


def ensure_dirs() -> None:
    for s in QUEUE_STATES:
        (QUEUE_DIR / s).mkdir(parents=True, exist_ok=True)
    (STATE_DIR / "agent_logs").mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path, obj: dict) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def jobs(state: str) -> List[dict]:
    d = QUEUE_DIR / state
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            j = read_json(p)
        except (json.JSONDecodeError, OSError):
            continue
        j["_path"] = str(p)
        out.append(j)
    return out


def find_job(job_id: str) -> Optional[dict]:
    for s in QUEUE_STATES:
        p = QUEUE_DIR / s / f"{job_id}.json"
        if p.exists():
            j = read_json(p)
            j["_state"] = s
            j["_path"] = str(p)
            return j
    return None


def next_job_id(kind: str, slug: str = "") -> str:
    ensure_dirs()
    counter = STATE_DIR / "next_id"
    n = int(counter.read_text()) if counter.exists() else 1
    counter.write_text(str(n + 1))
    slug = "".join(ch if ch.isalnum() else "-" for ch in slug.lower()).strip("-")[:24]
    return f"j{n:04d}-{kind.lower()}" + (f"-{slug}" if slug else "")


def campaign_start() -> Optional[float]:
    p = STATE_DIR / "START"
    if not p.exists():
        return None
    try:
        return float(read_json(p)["start_ts"])
    except Exception:
        return p.stat().st_mtime


def elapsed_hours(now: Optional[float] = None) -> Optional[float]:
    start = campaign_start()
    if start is None:
        return None
    return ((now or time.time()) - start) / 3600.0


def current_phase(now: Optional[float] = None) -> str:
    h = elapsed_hours(now)
    if h is None:
        return "NOT_STARTED"
    for name, a, b in C.PHASES:
        if a <= h < b:
            return name
    return "DONE"


def phase_end_hours(phase: str) -> Optional[float]:
    for name, _a, b in C.PHASES:
        if name == phase:
            return b
    return None


def recorded_job_ids() -> set:
    if not RESULTS_TSV.exists():
        return set()
    ids = set()
    for line in RESULTS_TSV.read_text().splitlines()[1:]:
        if line.strip():
            ids.add(line.split("\t")[0])
    return ids


def results_rows() -> List[Dict[str, str]]:
    if not RESULTS_TSV.exists():
        return []
    lines = RESULTS_TSV.read_text().splitlines()
    if not lines:
        return []
    cols = lines[0].split("\t")
    return [dict(zip(cols, l.split("\t"))) for l in lines[1:] if l.strip()]


def summary_of(run_dir: Path) -> Dict[str, str]:
    """Parse the last summary block (key: value lines after '---')."""
    p = Path(run_dir) / "summary.txt"
    if not p.exists():
        return {}
    out: Dict[str, str] = {}
    for line in p.read_text().splitlines():
        if line.strip() == "---":
            out = {}
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def gpu_free_gb() -> Dict[int, float]:
    """Free memory per physical GPU from nvidia-smi ({} if unavailable)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=30,
        )
    except Exception:
        return {}
    res = {}
    for line in out.strip().splitlines():
        i, free = [x.strip() for x in line.split(",")]
        res[int(i)] = float(free) / 1024.0
    return res


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def mem_need_gb(job: dict) -> float:
    if job.get("mem_gb"):
        return float(job["mem_gb"])
    return float(C.GPU_MEM_NEED_GB.get(job["kind"], 12))


def timeout_minutes(job: dict) -> float:
    kind = job["kind"]
    if job.get("timeout_min"):
        return float(job["timeout_min"])
    if kind == "L1":
        return float(C.PROXY_TIMEOUT_MIN)
    if kind == "L2":
        return float(C.L2_TIMEOUT_MIN) * (1.6 if job.get("params", {}).get("l2_mode") == "s1s2s3" else 1.0)
    if kind == "L3":
        return float(C.L3_TIMEOUT_HOURS) * 60
    if kind == "EVAL":
        return float(C.EVAL_TIMEOUT_MIN)
    return 10.0
