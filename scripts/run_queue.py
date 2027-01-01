#!/usr/bin/env python
"""
scripts/run_queue.py: run one shard of a job queue on one GPU, within a time budget.

    python scripts/run_queue.py --queue queues/tier1.txt --gpu 0 --shard 0/2 --time-budget-h 11.0
    python scripts/run_queue.py --queue queues/tier1.txt --gpu 1 --shard 1/2 --time-budget-h 11.0
    python scripts/run_queue.py --queue queues/tier1.txt --shard 0/2 --dry-run

Queue file: one shell-style command per line; '#' lines and blank lines are
ignored. Optional trailing annotations (after the command):
    python scripts/evaluate.py ...   #@ needs=T1/tiny_fp32_at/ckpt_last.pt,E0/x/metrics.json  #@ id=e1_fp32
  needs=  comma-separated paths, relative to the RESULTS root (or absolute),
          that must exist before the job may start; $VARS are expanded.
  id=     job name in logs/summary (default job<index>).
Commands are split with shlex (no shell); $RESULTS_DIR and other environment
variables in arguments are expanded; a leading `python`/`python3` is replaced
by this interpreter. The working directory is the repo root.

Sharding: job i (0-based index among non-comment lines) belongs to shard i % n.
Each job runs as a subprocess with CUDA_VISIBLE_DEVICES=<gpu>, RESULTS_DIR=<root>,
ADVC_DEADLINE_UNIX=<start + budget> (train_defense.py stops between epochs),
ADVC_QUEUE_SHARD=<k/n>; stdout+stderr are tee'd to <root>/_queue/logs/<queue>[_<dataset>]_<k>_<i>.log.

Scheduling: one pass in order; jobs whose needs are missing are deferred and
retried after the pass whenever their deps appear. While deferred jobs remain
and no dep is satisfiable, the queue polls (every --poll-s) as long as another
shard's queue is running (fresh heartbeat <root>/_queue/heartbeat_<k>.json in status
'running', not just 'waiting') or a live run lock exists under the root; otherwise it gives up on
them. No job starts after the budget is spent, or when less than
--min-remaining-min minutes remain (--min-remaining-train-min for train_defense.py jobs,
whose first epoch cannot be predicted by the trainer's own deadline check;
--min-remaining-train-tiny-min for TinyImageNet training; --min-remaining-long-min for
TinyImageNet pgd/transfer/combined/patch evaluations, which have no partial resume). Exit code 3
(missing dependency) or 5 (run busy in another process) re-defers a job (at most
--max-requeue times, at most once per --poll-s). Exit code 4 (train_defense.py:
ADVC_DEADLINE_UNIX reached, checkpoint saved) is status "deadline": not retried
this session; re-running the same queue next session resumes it. A failing job
never stops the queue.

Hard stop: a running job is terminated --grace-min minutes after the budget ends
(or at --hard-deadline-h after queue start, if given), so a job started just before
the budget end cannot push the session past Kaggle's 12 h limit. A terminated
training run loses only its unfinished epoch (ckpt_last.pt is written atomically).

Done cache: when a job exits 0, the run dirs it reported ("[evaluate] wrote <dir>",
"skip (done): <dir>", "[train_defense] run dir: <dir>", ...) are recorded in
<root>/_queue/done/<sha1 of the command>.json. Re-running the queue (next session,
after --restore) skips such a job WITHOUT starting Python/torch as long as every
recorded <dir>/metrics.json still exists; delete the run dir (or the marker) to redo it.

Work stealing (default on, --no-steal to disable): when this shard has nothing
runnable left, it runs jobs of the OTHER shards whose deps exist, that their owner
has not started ("not-started"/"deferred" in the owner's fresh summary) and is not
running, taking them from the END of the owner's list. Concurrent duplicates are
prevented by the scripts' run locks (exit 5 -> deferred) and the done cache. Only
evaluate.py / train_defense.py / efficiency.py / grad_sanity.py jobs are stolen.

Summary: <root>/_queue/summary_<queue-stem>[_<dataset>]_<k>.json, rewritten after every job:
per-job status (done | skipped | failed | deferred | deadline | not-started | killed),
exit code, duration, log path; jobs run for another shard are listed under "stolen".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import results_io as rio  # noqa: E402
from utils.model_io import resolve_results_root  # noqa: E402

ANNOT_RE = re.compile(r"#@\s*([A-Za-z_]+)\s*=\s*(\S+)")
STATUS_RE = re.compile(r"^ADVC_STATUS:\s*(\w+)")
# Lines by which the job scripts report their run directory (see "Done cache").
RUNDIR_RE = re.compile(r"^\[(?:evaluate|train_defense|efficiency|grad_sanity)\]\s+"
                       r"(?:wrote|skip \(done\):|run dir:)\s+(\S.*?)\s*$")
EXIT_MISSING, EXIT_DEADLINE, EXIT_BUSY = 3, 4, 5
LOCKED_SCRIPTS = ("evaluate.py", "train_defense.py", "efficiency.py", "grad_sanity.py")


def script_of(cmd: str) -> str | None:
    """File name of the first *.py token of a queue command (None if none)."""
    try:
        toks = shlex.split(cmd)
    except ValueError:
        return None
    return next((Path(t).name for t in toks if t.endswith(".py")), None)


def cmd_key(cmd: str) -> str:
    """Stable key of a queue command (whitespace-normalised, before $VAR expansion)."""
    return hashlib.sha1(" ".join(cmd.split()).encode("utf-8")).hexdigest()[:20]


# ── done cache ────────────────────────────────────────────────────────────────

def _rel_or_abs(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(p)


def done_marker_path(qdir: Path, cmd: str) -> Path:
    return qdir / "done" / f"{cmd_key(cmd)}.json"


def write_done_marker(qdir: Path, root: Path, cmd: str, run_dirs: list[str]) -> None:
    """Record that `cmd` finished and which run dirs it produced (no dirs -> no marker)."""
    dirs = sorted({_rel_or_abs(Path(d), root) for d in run_dirs if d})
    if not dirs:
        return
    try:
        rio.write_json_atomic(done_marker_path(qdir, cmd),
                              {"cmd": " ".join(cmd.split()), "run_dirs": dirs, "time_utc": rio.utc_now()})
    except Exception as exc:  # the cache is an optimisation only
        print(f"[queue] could not write done marker: {exc!r}", flush=True)


def cached_done(qdir: Path, root: Path, cmd: str) -> list[str] | None:
    """Run dirs of a cached finished job if ALL their metrics.json still exist, else None."""
    p = done_marker_path(qdir, cmd)
    if not p.is_file():
        return None
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if m.get("cmd") != " ".join(cmd.split()):
        return None
    dirs = m.get("run_dirs") or []
    if not dirs:
        return None
    for d in dirs:
        rd = Path(d) if Path(d).is_absolute() else root / d
        if not (rd / rio.METRICS_FILE).is_file():
            return None
    return dirs


# ── queue parsing ─────────────────────────────────────────────────────────────

def parse_queue(path: str | Path) -> list[dict]:
    """[{index, line_no, id, cmd (str), needs [str]}] for every job line."""
    jobs = []
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        cut = s.find("#@")
        cmd = (s[:cut] if cut >= 0 else s).rstrip()
        ann = dict((k.lower(), v) for k, v in ANNOT_RE.findall(s[cut:])) if cut >= 0 else {}
        if not cmd:
            continue
        idx = len(jobs)
        needs = [p for p in (ann.get("needs") or "").split(",") if p]
        jobs.append({"index": idx, "line_no": line_no, "id": ann.get("id") or f"job{idx:03d}",
                     "cmd": cmd, "needs": needs})
    return jobs


DATASET_RE = re.compile(r"--dataset[= ]+([A-Za-z0-9_-]+)")


def is_long_eval(cmd: str) -> bool:
    """TinyImageNet evaluate.py jobs whose attack runs for more than ~20 min at full size."""
    if script_of(cmd) != "evaluate.py" or job_dataset(cmd) != "tiny":
        return False
    m = re.search(r"--attack[= ]+(\S+)", cmd)
    return bool(m) and m.group(1) in ("pgd", "transfer", "combined", "patch")


def job_dataset(cmd: str) -> str | None:
    """'imagenette' / 'tiny' from a job command's --dataset argument (None if absent)."""
    m = DATASET_RE.search(cmd)
    if not m:
        return None
    v = m.group(1).lower()
    return "tiny" if v.startswith("tiny") else v


def parse_shard(text: str) -> tuple[int, int]:
    """'0/2' -> (0, 2)."""
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", text or "")
    if not m or int(m.group(2)) < 1 or int(m.group(1)) >= int(m.group(2)):
        raise SystemExit(f"--shard must look like k/n with 0 <= k < n, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def resolve_need(p: str, root: Path, env: dict) -> Path:
    """Expand $VARS (with the job env) and resolve relative to the results root."""
    old = dict(os.environ)
    try:
        os.environ.update(env)
        q = Path(os.path.expanduser(os.path.expandvars(p)))
    finally:
        os.environ.clear()
        os.environ.update(old)
    return q if q.is_absolute() else root / q


def build_argv(cmd: str, env: dict) -> list[str]:
    """shlex-split, expand $VARS with the job env, swap python -> sys.executable."""
    toks = shlex.split(cmd)
    old = dict(os.environ)
    try:
        os.environ.update(env)
        toks = [os.path.expanduser(os.path.expandvars(t)) for t in toks]
    finally:
        os.environ.clear()
        os.environ.update(old)
    if toks and toks[0] in ("python", "python3"):
        toks[0] = sys.executable
    return toks


# ── heartbeat ─────────────────────────────────────────────────────────────────

class Heartbeat:
    """Writes <root>/_queue/heartbeat_<k>.json every `period` s in a thread."""

    def __init__(self, qdir: Path, shard: tuple[int, int], queue: str, period: float) -> None:
        self.path = qdir / f"heartbeat_{shard[0]}.json"
        self.shard, self.queue, self.period = shard, queue, period
        self.state = {"status": "running", "current_job": None}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def write(self) -> None:
        try:
            rio.write_json_atomic(self.path, {
                "pid": os.getpid(), "hostname": socket.gethostname(), "shard": f"{self.shard[0]}/{self.shard[1]}",
                "queue": self.queue, "time_unix": time.time(), "time_utc": rio.utc_now(),
                "period_s": self.period, **self.state})
        except Exception as exc:
            print(f"[queue] heartbeat write failed: {exc!r}", flush=True)

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            self.write()

    def start(self) -> None:
        self.write()
        self._thread.start()

    def stop(self, status: str = "finished") -> None:
        self._stop.set()
        self.state["status"] = status
        self.state["current_job"] = None
        self.write()


def other_shards_alive(qdir: Path, my_shard: int, period: float) -> list[str]:
    """Heartbeat files of OTHER shards that are fresh and in status 'running'."""
    alive = []
    for p in qdir.glob("heartbeat_*.json"):
        if p.name == f"heartbeat_{my_shard}.json":
            continue
        try:
            hb = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        fresh = time.time() - float(hb.get("time_unix", 0)) < max(3 * float(hb.get("period_s", period)), 180.0)
        # "running" = in its first pass or running a job; "waiting" shards only poll for deps
        # (two waiting shards must not keep each other alive until the budget runs out).
        if fresh and hb.get("status") == "running":
            alive.append(f"{p.name} ({hb.get('queue')}, job {hb.get('current_job')})")
    return alive


def other_shard_views(qdir: Path, my_shard: int, queue_stem: str, period: float) -> dict[int, dict]:
    """{shard k: {"current_job": id|None, "status": {job index: status}}} for every OTHER
    shard of the same queue whose heartbeat is fresh (written this session)."""
    out: dict[int, dict] = {}
    for p in qdir.glob("heartbeat_*.json"):
        try:
            k = int(p.stem.split("_", 1)[1])
            hb = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if k == my_shard or hb.get("queue") != queue_stem:
            continue
        if time.time() - float(hb.get("time_unix", 0)) >= max(3 * float(hb.get("period_s", period)), 180.0):
            continue
        status: dict[int, str] = {}
        try:
            s = json.loads((qdir / f"summary_{queue_stem}_{k}.json").read_text(encoding="utf-8"))
            for j in s.get("jobs") or []:
                status[int(j["index"])] = str(j.get("status"))
            for j in s.get("stolen") or []:          # jobs that shard ran for a third shard
                status.setdefault(int(j["index"]), str(j.get("status")))
        except Exception:
            pass
        out[k] = {"current_job": hb.get("current_job"), "status": status}
    return out


def running_elsewhere(views: dict[int, dict], job_id: str) -> bool:
    """True if another shard's heartbeat says it is running `job_id` right now."""
    return any(v.get("current_job") == job_id for v in views.values())


# ── running ───────────────────────────────────────────────────────────────────

def run_job(job: dict, argv: list[str], env: dict, log_path: Path, hard_deadline: float | None) -> dict:
    """Run one job, tee'ing output to log_path. Returns {exit_code, status_line, seconds, killed}."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    status_line = None
    killed = False
    run_dirs: list[str] = []
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n===== {rio.utc_now()} job {job['id']} (line {job['line_no']}) =====\n"
                  f"$ {' '.join(shlex.quote(a) for a in argv)}\n")
        log.flush()
        try:
            proc = subprocess.Popen(argv, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")
        except OSError as exc:
            log.write(f"[queue] could not start: {exc!r}\n")
            return {"exit_code": 127, "status_line": None, "seconds": 0.0, "killed": False,
                    "error": repr(exc)}
        killer = None
        if hard_deadline is not None:
            def _kill() -> None:
                nonlocal killed
                while proc.poll() is None:
                    if time.time() > hard_deadline:
                        killed = True
                        proc.terminate()
                        try:
                            proc.wait(60)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        return
                    time.sleep(5)
            killer = threading.Thread(target=_kill, daemon=True)
            killer.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            m = STATUS_RE.match(line.strip())
            if m:
                status_line = m.group(1)
            m = RUNDIR_RE.match(line.strip())
            if m:
                run_dirs.append(m.group(1))
        proc.wait()
        log.write(f"===== exit {proc.returncode} after {time.time() - t0:.1f}s =====\n")
    return {"exit_code": proc.returncode, "status_line": status_line,
            "seconds": round(time.time() - t0, 1), "killed": killed, "run_dirs": run_dirs}


def classify(res: dict) -> str:
    """Job status from exit code (+ the ADVC_STATUS line when printed)."""
    if res.get("killed"):
        return "killed"
    code = res["exit_code"]
    if code == 0:
        return "skipped" if res.get("status_line") == "skipped" else "done"
    if code in (EXIT_MISSING, EXIT_BUSY):
        return "deferred"
    if code == EXIT_DEADLINE:  # train_defense.py stopped between epochs; resumable next session
        return "deadline"
    return "failed"


def main(argv: list[str] | None = None) -> int:
    """Run (or --dry-run) one shard of a queue."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", required=True)
    ap.add_argument("--gpu", type=int, default=None, help="GPU index (default: shard index)")
    ap.add_argument("--shard", default="0/1", help="k/n")
    ap.add_argument("--time-budget-h", type=float, default=11.0)
    ap.add_argument("--min-remaining-min", type=float, default=20.0,
                    help="do not START a job with less than this many minutes of budget left")
    ap.add_argument("--min-remaining-train-min", type=float, default=45.0,
                    help="the same for train_defense.py jobs (a fresh run's first epoch is not "
                         "covered by the trainer's own deadline check)")
    ap.add_argument("--min-remaining-train-tiny-min", type=float, default=75.0,
                    help="the same for TinyImageNet trainings: one epoch is 6219 steps (~15-30 min GPU-bound, "
                         "~60 min if data loading is slow) and a fresh run's epoch 1 is not deadline-checked")
    ap.add_argument("--min-remaining-long-min", type=float, default=40.0,
                    help="the same for long evaluations (TinyImageNet pgd/transfer/combined/patch, up to "
                         "~36 min; evaluate.py has no partial resume, so a killed one is lost)")
    ap.add_argument("--hard-deadline-h", type=float, default=None,
                    help="terminate a running job this many hours after queue start "
                         "(default: budget end + --grace-min)")
    ap.add_argument("--grace-min", type=float, default=30.0,
                    help="default hard stop = this many minutes after the budget ends; <= 0 disables it")
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--max-requeue", type=int, default=3, help="re-defer limit for exit code 3/5")
    ap.add_argument("--no-steal", action="store_true", help="never run jobs that belong to other shards")
    ap.add_argument("--no-cache", action="store_true", help="ignore the done cache (always start every job)")
    ap.add_argument("--match", default=None,
                    help="run only the jobs whose command contains this text (e.g. '--exp-id E0_repro')")
    ap.add_argument("--dataset", default="all", choices=("all", "imagenette", "tiny"),
                    help="run only the jobs whose command has --dataset <this> (multi-account split); "
                         "summaries are then named summary_<queue>_<dataset>_<k>.json")
    ap.add_argument("--out", default=None, help="results root (default resolve_results_root())")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    shard = parse_shard(args.shard)
    gpu = shard[0] if args.gpu is None else int(args.gpu)
    root = Path(args.out).expanduser().resolve() if args.out else resolve_results_root()
    qpath = Path(args.queue)
    if not qpath.is_absolute() and not qpath.exists():
        qpath = REPO_ROOT / qpath
    all_jobs = parse_queue(qpath)
    if args.dataset != "all":
        all_jobs = [j for j in all_jobs if job_dataset(j["cmd"]) == args.dataset]
    if args.match:
        all_jobs = [j for j in all_jobs if args.match in j["cmd"]]
    qtag = qpath.stem + ("" if args.dataset == "all" else f"_{args.dataset}")
    jobs = [j for j in all_jobs if j["index"] % shard[1] == shard[0]]
    qdir = root / "_queue"
    poll = float(args.poll_s)
    t_start = time.time()
    budget_s = float(args.time_budget_h) * 3600.0
    deadline = t_start + budget_s
    if args.hard_deadline_h:
        hard: float | None = t_start + float(args.hard_deadline_h) * 3600.0
    elif args.grace_min is not None and float(args.grace_min) > 0:
        hard = deadline + float(args.grace_min) * 60.0
    else:
        hard = None
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "RESULTS_DIR": str(root),
                "ADVC_DEADLINE_UNIX": str(int(deadline)), "ADVC_QUEUE_SHARD": f"{shard[0]}/{shard[1]}",
                "PYTHONUNBUFFERED": "1"})

    def deps(job: dict) -> list[tuple[str, bool]]:
        return [(n, resolve_need(n, root, env).exists()) for n in job["needs"]]

    print(f"[queue] {qpath} : {len(all_jobs)} jobs, shard {shard[0]}/{shard[1]} -> {len(jobs)} jobs, "
          f"GPU {gpu}, root {root}, budget {args.time_budget_h} h"
          + (f", hard stop at {(hard - t_start) / 3600:.2f} h" if hard else ""), flush=True)
    if args.dry_run:
        for j in jobs:
            d = deps(j)
            ok = all(e for _, e in d)
            cached = (not args.no_cache) and cached_done(qdir, root, j["cmd"]) is not None
            print(f"  [{j['index']:3d}] {j['id']:<28} deps {'OK ' if ok else 'MISSING'} "
                  f"{'[done: cached] ' if cached else ''}"
                  f"{' '.join(('+' if e else '-') + n for n, e in d)}\n        {j['cmd']}")
        return 0

    qdir.mkdir(parents=True, exist_ok=True)
    summary_path = qdir / f"summary_{qtag}_{shard[0]}.json"
    statuses = ("done", "skipped", "failed", "deferred", "deadline", "not-started", "killed")

    def new_state(j: dict, owner: int | None = None) -> dict:
        s = {"id": j["id"], "index": j["index"], "line_no": j["line_no"], "cmd": j["cmd"],
             "needs": j["needs"], "status": "not-started", "attempts": 0, "runs": []}
        if owner is not None:
            s["owner_shard"] = owner
        return s

    state = {j["index"]: new_state(j) for j in jobs}
    stolen: dict[int, dict] = {}   # jobs of other shards run here (work stealing)

    def st_of(job: dict) -> dict:
        return state[job["index"]] if job["index"] in state else stolen[job["index"]]

    def save_summary(final: bool = False) -> None:
        rio.write_json_atomic(summary_path, {
            "queue": str(qpath), "shard": f"{shard[0]}/{shard[1]}", "gpu": gpu, "root": str(root),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
            "updated_utc": rio.utc_now(), "elapsed_h": round((time.time() - t_start) / 3600, 3),
            "budget_h": args.time_budget_h, "final": final,
            "counts": {s: sum(1 for v in state.values() if v["status"] == s) for s in statuses},
            "jobs": [state[j["index"]] for j in jobs],
            "counts_stolen": {s: sum(1 for v in stolen.values() if v["status"] == s) for s in statuses},
            "stolen": [stolen[i] for i in sorted(stolen)]})

    hb = Heartbeat(qdir, shard, qtag, max(10.0, poll))
    hb.start()

    def need_min(job: dict | None) -> tuple[float, str]:
        """Minutes of budget `job` needs before it may start, and the job kind."""
        need, kind = float(args.min_remaining_min), "job"
        if job is not None and script_of(job["cmd"]) == "train_defense.py":
            need, kind = max(need, float(args.min_remaining_train_min)), "training job"
            if job_dataset(job["cmd"]) == "tiny":
                need, kind = max(need, float(args.min_remaining_train_tiny_min)), "TinyImageNet training job"
        elif job is not None and is_long_eval(job["cmd"]):
            need, kind = max(need, float(args.min_remaining_long_min)), "long TinyImageNet evaluation"
        return need, kind

    def can_start(job: dict | None = None) -> bool:
        remaining = deadline - time.time()
        return remaining > 0 and remaining >= need_min(job)[0] * 60.0

    def views() -> dict[int, dict]:
        return other_shard_views(qdir, shard[0], qtag, poll)

    def cache_skip(job: dict) -> bool:
        """Mark `job` skipped without starting it if the done cache says it is finished."""
        if args.no_cache:
            return False
        dirs = cached_done(qdir, root, job["cmd"])
        if dirs is None:
            return False
        st = st_of(job)
        st.pop("reason", None)
        st.update(status="skipped", cached=True, run_dirs=dirs)
        print(f"[queue] skip [{job['index']}] {job['id']}: done (cache; metrics.json present in {dirs})",
              flush=True)
        return True

    def launch(job: dict) -> str:
        st = st_of(job)
        st["attempts"] += 1
        st.pop("reason", None)
        hb.state["current_job"] = job["id"]
        hb.write()
        log_path = qdir / "logs" / f"{qtag}_{shard[0]}_{job['index']:03d}.log"
        tag = f" (stolen from shard {st['owner_shard']})" if "owner_shard" in st else ""
        print(f"\n[queue] >>> [{job['index']}] {job['id']}{tag} (attempt {st['attempts']}, "
              f"{(deadline - time.time()) / 3600:.2f} h left)\n        {job['cmd']}", flush=True)
        res = run_job(job, build_argv(job["cmd"], env), env, log_path, hard)
        status = classify(res)
        if res.get("exit_code") == 0 and not res.get("killed"):
            write_done_marker(qdir, root, job["cmd"], res.get("run_dirs") or [])
        st["runs"].append({**res, "status": status, "end_utc": rio.utc_now()})
        st.update(status=status, exit_code=res["exit_code"], seconds=res["seconds"], log=str(log_path))
        if status == "deferred":
            st["retry_after"] = time.time() + poll
            st["reason"] = f"exit {res['exit_code']} (missing dependency / run busy)"
        hb.state["current_job"] = None
        hb.write()
        print(f"[queue] <<< [{job['index']}] {job['id']}: {status} (exit {res['exit_code']}, "
              f"{res['seconds']:.0f}s)", flush=True)
        save_summary()
        return status

    def steal_one() -> bool:
        """Run one job of another live shard of this queue; True if a job was started."""
        if args.no_steal or shard[1] < 2 or not can_start():
            return False
        v = views()
        if not v:
            return False
        for job in reversed(all_jobs):
            k = job["index"] % shard[1]
            if k == shard[0] or k not in v:
                continue
            if script_of(job["cmd"]) not in LOCKED_SCRIPTS:
                continue
            ent = stolen.get(job["index"])
            if ent is not None and (ent["status"] not in ("not-started", "deferred")
                                    or ent["attempts"] > int(args.max_requeue)
                                    or time.time() < ent.get("retry_after", 0.0)):
                continue
            owner_st = v[k]["status"].get(job["index"])
            # not-started: the owner has not reached it yet. deferred: only while the owner is
            # busy running another job (an idle owner retries its own deferred jobs itself).
            if not (owner_st == "not-started" or (owner_st == "deferred" and v[k].get("current_job"))):
                continue
            if running_elsewhere(v, job["id"]) or not can_start(job):
                continue
            if any(not e for _, e in deps(job)):
                continue
            if ent is None:
                stolen[job["index"]] = new_state(job, owner=k)
            if cache_skip(job):
                continue
            launch(job)
            return True
        return False

    try:
        save_summary()
        deferred: list[dict] = []
        for job in jobs:
            if cache_skip(job):
                continue
            if not can_start():
                print("[queue] budget exhausted: no more jobs are started", flush=True)
                break
            st = state[job["index"]]
            missing = [n for n, e in deps(job) if not e]
            if missing:
                st.update(status="deferred", reason=f"missing {missing}")
                deferred.append(job)
                print(f"[queue] defer [{job['index']}] {job['id']}: missing {missing}", flush=True)
                save_summary()
                continue
            if not can_start(job):
                _need, _kind = need_min(job)
                st["reason"] = f"less than {_need:g} min left for a {_kind}"
                print(f"[queue] not starting [{job['index']}] {job['id']}: {st['reason']}", flush=True)
                continue
            if running_elsewhere(views(), job["id"]):
                st.update(status="deferred", reason="running on another shard", retry_after=time.time() + poll)
                deferred.append(job)
                continue
            if launch(job) == "deferred":
                deferred.append(job)
        save_summary()

        idle_checks = 0
        while can_start():
            progressed = False
            for job in list(deferred):
                if not can_start():
                    break
                st = st_of(job)
                if any(not e for _, e in deps(job)) or time.time() < st.get("retry_after", 0.0):
                    continue
                if cache_skip(job):
                    deferred.remove(job)
                    progressed = True
                    continue
                if not can_start(job):
                    continue
                if st["attempts"] > int(args.max_requeue):
                    st.update(status="deferred", reason=f"gave up after {st['attempts']} attempts (exit 3/5)")
                    deferred.remove(job)
                    continue
                if running_elsewhere(views(), job["id"]):
                    st.update(reason="running on another shard", retry_after=time.time() + poll)
                    continue
                deferred.remove(job)
                if launch(job) == "deferred":
                    # exit 3/5: the job itself found a dependency missing / its run busy.
                    deferred.append(job)
                else:
                    progressed = True
            if progressed:
                idle_checks = 0
                continue
            if steal_one():
                idle_checks = 0
                continue
            alive = other_shards_alive(qdir, shard[0], poll)
            if not deferred and (args.no_steal or not alive):
                break  # own work finished and no live shard left to steal from
            locks = [str(p) for p in rio.iter_live_locks(root)]
            idle_checks = 0 if (alive or locks) else idle_checks + 1
            # Give up only after 3 consecutive idle checks (another shard may still be starting).
            if idle_checks >= 3:
                for job in deferred:
                    st_of(job).update(
                        status="deferred",
                        reason="dependencies missing and no other queue shard or live run is producing them: "
                               + str([n for n, e in deps(job) if not e]))
                print(f"[queue] giving up on {len(deferred)} deferred jobs: no producer alive", flush=True)
                break
            print(f"[queue] {len(deferred)} deferred; waiting {poll:.0f}s for producers / jobs to steal "
                  f"(shards running: {alive or '-'}; live locks: {len(locks)})", flush=True)
            save_summary()
            hb.state["status"] = "waiting"  # a waiting shard is not a producer for the others
            hb.write()
            time.sleep(poll)
            hb.state["status"] = "running"
        else:
            for job in deferred:
                st = st_of(job)
                st["reason"] = (st["reason"] + "; " if st.get("reason") else "") + "budget exhausted while deferred"
    finally:
        save_summary(final=True)
        hb.stop("finished")

    counts: dict = {}
    for v in state.values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    scounts: dict = {}
    for v in stolen.values():
        scounts[v["status"]] = scounts.get(v["status"], 0) + 1
    print(f"\n[queue] finished shard {shard[0]}/{shard[1]} in {(time.time() - t_start) / 3600:.2f} h: {counts}"
          + (f"; run for other shards: {scounts}" if stolen else ""))
    print(f"[queue] summary: {summary_path}")
    for v in list(state.values()) + list(stolen.values()):
        if v["status"] in ("failed", "deferred", "deadline", "killed") or (
                v["status"] == "not-started" and v.get("reason")):
            print(f"  {v['status']:<11} [{v['index']}] {v['id']}  {v.get('reason', '')}  log={v.get('log', '-')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
