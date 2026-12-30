"""
utils/results_io.py

Run-directory I/O for the Dec 2026 revision scripts (scripts/evaluate.py,
scripts/train_defense.py, scripts/run_queue.py).

Layout: one directory per run,

    <root>/<exp_id>/<run_name>/
        metrics.json        written LAST and atomically; its existence == "done"
        preds.npz           per-image arrays (atomic: savez_compressed to tmp + os.replace)
        .lock               O_EXCL marker; JSON {pid, hostname, started_unix, ...}
        running.json        progress / heartbeat while a process works on the run
        failed.json         + failed_traceback.txt when the last attempt raised
                            (a failed run is NOT done; the next attempt archives
                            the old failed.json as failed_<utc>.json)

<root> comes from utils.model_io.resolve_results_root() (env RESULTS_DIR,
else /kaggle/working/results if /kaggle/working exists, else ./results).

Lock staleness rule (conservative): a .lock is LIVE when
  * it was written on THIS host, its pid is alive, and its heartbeat (the
    file's mtime, refreshed by RunLock.heartbeat()) is younger than
    `stale_same_host_s` (default 2 h); or
  * it was written on ANOTHER host and its heartbeat is younger than
    `stale_foreign_s` (default 30 min). Kaggle sessions never share a
    filesystem, so a foreign lock is normally a leftover from a restored
    results dataset; kaggle_setup.py also skips lock files when restoring.
Anything else is stale and is broken (with a printed note) by acquire.

Pure Python + numpy (torch is never imported here).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import socket
import tempfile
import time
import traceback as _tb
from pathlib import Path
from typing import Any, Iterator

from utils.runlog import (
    atomic_write_text, git_info, hardware_info, library_versions, to_jsonable,
)

METRICS_FILE = "metrics.json"
PREDS_FILE = "preds.npz"
LOCK_FILE = ".lock"
RUNNING_FILE = "running.json"
FAILED_FILE = "failed.json"
FAILED_TB_FILE = "failed_traceback.txt"

DEFAULT_STALE_SAME_HOST_S = 2 * 3600.0
DEFAULT_STALE_FOREIGN_S = 30 * 60.0
HEARTBEAT_MIN_INTERVAL_S = 30.0


def utc_now() -> str:
    """Current UTC time as an ISO-8601 'Z' string (seconds)."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp() -> str:
    """Current UTC time as a filename-safe stamp, e.g. 20261230T181501Z."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ── paths / status ────────────────────────────────────────────────────────────

def run_dir(root: str | Path, exp_id: str, run_name: str, create: bool = False) -> Path:
    """<root>/<exp_id>/<run_name> (created when `create`).

    Raises:
        ValueError: exp_id or run_name is empty or contains a path separator.
    """
    for label, v in (("exp_id", exp_id), ("run_name", run_name)):
        if not v or "/" in v or "\\" in v or v in (".", ".."):
            raise ValueError(f"{label} must be a non-empty single path component, got {v!r}")
    d = Path(root) / exp_id / run_name
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def is_done(rd: str | Path) -> bool:
    """True iff <rd>/metrics.json exists (it is written last, atomically)."""
    return (Path(rd) / METRICS_FILE).is_file()


def read_metrics(rd: str | Path) -> dict | None:
    """Parsed metrics.json, or None if absent / unreadable."""
    p = Path(rd) / METRICS_FILE
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_json_atomic(path: str | Path, obj: Any, indent: int | None = 1) -> Path:
    """Atomically write `obj` (made JSON-safe by runlog.to_jsonable) to `path`."""
    path = Path(path)
    text = json.dumps(to_jsonable(obj), indent=indent, allow_nan=False)
    atomic_write_text(path, text + "\n")
    return path


def write_metrics(rd: str | Path, metrics: dict) -> Path:
    """Atomically write <rd>/metrics.json (marks the run done). Clears
    running.json and archives a stale failed.json from an earlier attempt."""
    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    p = write_json_atomic(rd / METRICS_FILE, metrics)
    _archive_failed(rd)
    try:
        (rd / RUNNING_FILE).unlink()
    except OSError:
        pass
    return p


def write_preds(rd: str | Path, **arrays: Any) -> Path:
    """Atomically write <rd>/preds.npz with np.savez_compressed(**arrays).

    Values are converted with np.asarray (torch tensors via .cpu().numpy()).
    The temp file is written through a file object, so numpy does not append
    a second '.npz' suffix, then moved into place with os.replace.
    """
    import numpy as np

    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    clean: dict = {}
    for k, v in arrays.items():
        if v is None:
            continue
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        clean[k] = np.asarray(v)
    target = rd / PREDS_FILE
    fd, tmp = tempfile.mkstemp(prefix=PREDS_FILE + ".", suffix=".tmp", dir=str(rd))
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **clean)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, str(target))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def _archive_failed(rd: Path) -> None:
    """Rename failed.json / failed_traceback.txt to failed_<utc>.* (history)."""
    stamp = utc_stamp()
    for name in (FAILED_FILE, FAILED_TB_FILE):
        p = rd / name
        if p.is_file():
            stem, dot, ext = name.partition(".")
            try:
                os.replace(str(p), str(rd / f"{stem}_{stamp}{dot}{ext}"))
            except OSError:
                pass


def write_failed(rd: str | Path, exc: BaseException | None, tb: str | None = None,
                 extra: dict | None = None) -> Path:
    """Write <rd>/failed.json and failed_traceback.txt. Does not mark done."""
    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    if tb is None:
        tb = _tb.format_exc()
    payload = {"status": "failed", "time_utc": utc_now(), "hostname": socket.gethostname(),
               "pid": os.getpid(),
               "error_type": type(exc).__name__ if exc is not None else None,
               "error": str(exc) if exc is not None else None, "traceback": tb}
    if extra:
        payload["extra"] = extra
    atomic_write_text(rd / FAILED_TB_FILE, tb or "")
    p = write_json_atomic(rd / FAILED_FILE, payload)
    try:
        (rd / RUNNING_FILE).unlink()
    except OSError:
        pass
    return p


# ── environment ───────────────────────────────────────────────────────────────

def env_info() -> dict:
    """Provenance for metrics.json: git (sha, branch, dirty flag), library
    versions (torch/torchvision/timm/bitsandbytes/torchattacks/numpy/PyYAML,
    CUDA, cuDNN), hardware (GPU names, memory, nvidia-smi), hostname and the
    CUDA_VISIBLE_DEVICES / RESULTS_DIR environment. Reuses utils/runlog.py."""
    return {
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "git": git_info(),
        "versions": library_versions(),
        "hardware": hardware_info(),
        "env": {k: os.environ.get(k) for k in (
            "CUDA_VISIBLE_DEVICES", "RESULTS_DIR", "ADVC_DEADLINE_UNIX", "ADVC_QUEUE_SHARD",
            "KAGGLE_KERNEL_RUN_TYPE", "PYTHONHASHSEED")},
        "time_utc": utc_now(),
    }


# ── locking ───────────────────────────────────────────────────────────────────

def _pid_alive(pid: int) -> bool:
    """True if a process with this pid exists on this host (POSIX semantics;
    on Windows a best-effort check that never raises)."""
    if pid <= 0:
        return False
    if os.name == "nt":  # local dev only; Kaggle is Linux
        try:
            import ctypes

            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # type: ignore[attr-defined]
            if h:
                ctypes.windll.kernel32.CloseHandle(h)  # type: ignore[attr-defined]
                return True
            return False
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def read_lock(lock_path: str | Path) -> dict | None:
    """Parsed lock JSON (+ 'heartbeat_age_s' from mtime), or None if absent."""
    p = Path(lock_path)
    try:
        st = p.stat()
    except OSError:
        return None
    try:
        info = json.loads(p.read_text(encoding="utf-8") or "{}")
    except Exception:
        info = {"unreadable": True}
    info["heartbeat_age_s"] = max(0.0, time.time() - st.st_mtime)
    return info


def lock_is_live(lock_path: str | Path,
                 stale_same_host_s: float = DEFAULT_STALE_SAME_HOST_S,
                 stale_foreign_s: float = DEFAULT_STALE_FOREIGN_S) -> bool:
    """Apply the module-docstring staleness rule to one .lock file."""
    info = read_lock(lock_path)
    if info is None:
        return False
    age = float(info.get("heartbeat_age_s", 1e18))
    if info.get("hostname") == socket.gethostname():
        return _pid_alive(int(info.get("pid", -1) or -1)) and age < stale_same_host_s
    return age < stale_foreign_s


def iter_live_locks(root: str | Path, max_depth: int = 3) -> Iterator[Path]:
    """Yield every live .lock at most `max_depth` directories below `root`
    (run dirs are <root>/<exp_id>/<run_name>/.lock = depth 2)."""
    root = Path(root)
    if not root.is_dir():
        return
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).parts) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith("_")]  # skip _queue, _calibration ...
        if LOCK_FILE in filenames:
            p = Path(dirpath) / LOCK_FILE
            if lock_is_live(p):
                yield p


class LockBusy(RuntimeError):
    """Raised by RunLock.acquire when another live process holds the lock."""


class RunLock:
    """O_EXCL lock on a run directory, with heartbeat and running.json.

    Usage:
        with RunLock(rd, info={"argv": sys.argv}) as lk:
            ...; lk.heartbeat(progress={"batch": b, "of": nb})
    """

    def __init__(self, rd: str | Path, info: dict | None = None,
                 stale_same_host_s: float = DEFAULT_STALE_SAME_HOST_S,
                 stale_foreign_s: float = DEFAULT_STALE_FOREIGN_S) -> None:
        self.rd = Path(rd)
        self.path = self.rd / LOCK_FILE
        self.running_path = self.rd / RUNNING_FILE
        self.info = dict(info or {})
        self.stale_same_host_s = stale_same_host_s
        self.stale_foreign_s = stale_foreign_s
        self.held = False
        self._last_hb = 0.0

    def _payload(self) -> dict:
        return {"pid": os.getpid(), "hostname": socket.gethostname(),
                "started_unix": time.time(), "started_utc": utc_now(), **self.info}

    def acquire(self) -> "RunLock":
        """Create the lock (breaking a stale one once). Raises LockBusy."""
        self.rd.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                if attempt == 0 and not lock_is_live(self.path, self.stale_same_host_s, self.stale_foreign_s):
                    old = read_lock(self.path)
                    print(f"[results_io] breaking stale lock {self.path}: {old}", flush=True)
                    try:
                        os.unlink(str(self.path))
                    except OSError:
                        pass
                    continue
                raise LockBusy(f"{self.path} is held by a live process: {read_lock(self.path)}")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(to_jsonable(self._payload())))
            self.held = True
            self.heartbeat(force=True)
            return self
        raise LockBusy(f"could not acquire {self.path}")

    def heartbeat(self, progress: dict | None = None, force: bool = False) -> None:
        """Refresh the lock mtime and running.json (rate-limited to one write
        per HEARTBEAT_MIN_INTERVAL_S unless `force`). Never raises."""
        if not self.held:
            return
        now = time.time()
        if not force and now - self._last_hb < HEARTBEAT_MIN_INTERVAL_S:
            return
        self._last_hb = now
        try:
            os.utime(str(self.path), None)
            write_json_atomic(self.running_path, {
                "pid": os.getpid(), "hostname": socket.gethostname(), "heartbeat_utc": utc_now(),
                "heartbeat_unix": now, "progress": progress, **self.info})
        except Exception as exc:  # heartbeat must never kill a run
            print(f"[results_io] heartbeat failed: {exc!r}", flush=True)

    def release(self) -> None:
        """Remove the lock and running.json (only if this process holds it)."""
        if not self.held:
            return
        self.held = False
        for p in (self.path, self.running_path):
            try:
                p.unlink()
            except OSError:
                pass

    def __enter__(self) -> "RunLock":
        return self.acquire()

    def __exit__(self, et, ev, tb) -> bool:
        self.release()
        return False


# ── misc ──────────────────────────────────────────────────────────────────────

def file_sha256(path: str | Path, max_bytes: int | None = 64 * 1024 * 1024) -> dict:
    """{"sha256", "bytes_hashed", "size", "partial"} of a file; only the first
    `max_bytes` are hashed when given (checkpoints can be ~90 MB each)."""
    import hashlib

    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    done = 0
    with open(p, "rb") as f:
        while True:
            want = 1 << 20
            if max_bytes is not None:
                want = min(want, max_bytes - done)
                if want <= 0:
                    break
            chunk = f.read(want)
            if not chunk:
                break
            h.update(chunk)
            done += len(chunk)
    return {"sha256": h.hexdigest(), "bytes_hashed": done, "size": size,
            "partial": bool(max_bytes is not None and size > max_bytes)}
