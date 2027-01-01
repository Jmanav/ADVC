#!/usr/bin/env python
"""Periodic backup of the results tree to a private Kaggle dataset.

Why: a Kaggle commit that is killed (12 h limit, GPU quota exhausted) may not
save its notebook output, and with it every checkpoint of the session. This
uploads a snapshot of RESULTS_DIR every --every-min minutes, so at most that
much work is lost. Attach the dataset (or the notebook output, whichever is
newer) to the next session; the notebook restores the newest snapshot.

    python scripts/backup_results.py --dataset USER/advc-revision-results --every-min 60
    python scripts/backup_results.py --dataset USER/advc-revision-results --once
    python scripts/backup_results.py --dataset USER/advc-revision-results --check

Needs KAGGLE_USERNAME and KAGGLE_KEY in the environment (the notebook sets them
from Kaggle secrets) and the `kaggle` CLI (preinstalled on Kaggle images).

Snapshot rules:
  * written to <working>/_backup_stage/results, hard-linked for files >= 16 MB
    (checkpoints, preds; these are only ever replaced atomically, so a link is a
    consistent copy) and copied for smaller files (logs and epochs.jsonl are
    appended in place, so a link would not be a snapshot);
  * metrics.json files and _queue/done/ are captured FIRST: a run that is "done"
    in the snapshot therefore always has its final checkpoint / preds in it;
  * skipped: .lock, running.json, heartbeat_*.json, *.tmp, *.partial and
    ckpt_epoch*.pt (a copy of ckpt_last.pt; every consumer reads ckpt_last.pt);
  * _snapshot.json (unix time) is written into the snapshot; the notebook uses it
    to restore only the newest of several attached results trees.
The stage dir is deleted after every upload (it lives under /kaggle/working and
must not end up in the notebook output).

Loop mode stops when <stage-parent>/_backup_stop exists: it then makes one final
upload and exits. Upload errors are logged and never stop the experiments.
Exit codes: 0 ok, 1 error (--once / --check), 2 bad credentials.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import results_io as rio  # noqa: E402
from utils.model_io import resolve_results_root  # noqa: E402

SKIP = [rio.LOCK_FILE, rio.RUNNING_FILE, "heartbeat_*.json", "*.tmp", "*.partial", "ckpt_epoch*.pt"]
LINK_MIN_BYTES = 16 * 1024 * 1024
SNAPSHOT_FILE = "_snapshot.json"
# Word-bounded, so sizes/ratings such as "1403MB" or "0.4038" in normal CLI output never match.
ERROR_RE = re.compile(r"\b4(?:0[0-9]|1[0-9]|29)\b|\b5[0-9][0-9] server error|client error|traceback|unauthorized|forbidden", re.I)


def log(msg: str) -> None:
    """Timestamped, flushed print."""
    print(f"[backup {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kaggle(args: list[str], timeout: int = 3600) -> tuple[int, str]:
    """Run the kaggle CLI; return (exit code, combined output)."""
    try:
        p = subprocess.run(["kaggle"] + args, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError:
        return 127, "kaggle CLI not found"
    except subprocess.TimeoutExpired:
        return 124, f"kaggle {' '.join(args[:2])} timed out after {timeout}s"


def looks_ok(rc: int, out: str) -> bool:
    """The CLI sometimes exits 0 after printing an error; check both."""
    return rc == 0 and not ERROR_RE.search(out)


def token_env() -> None:
    """New-style API tokens (KGAT_...) are read from KAGGLE_API_TOKEN by kaggle >= 1.8."""
    key = os.environ.get("KAGGLE_KEY") or ""
    if key.startswith("KGAT_") and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = key
        log("KAGGLE_KEY is a new-style token; also passing it as KAGGLE_API_TOKEN")


def check_credentials(dataset: str) -> int:
    """0 if the API accepts the credentials (dataset may not exist yet), 2 otherwise."""
    if not os.environ.get("KAGGLE_USERNAME") or not os.environ.get("KAGGLE_KEY"):
        log("KAGGLE_USERNAME / KAGGLE_KEY not set")
        return 2
    owner = dataset.split("/")[0]
    if owner != os.environ["KAGGLE_USERNAME"]:
        log(f"dataset owner {owner!r} != KAGGLE_USERNAME {os.environ['KAGGLE_USERNAME']!r}")
        return 2
    token_env()
    # Authentication: listing your own datasets works whether or not the target exists.
    rc, out = kaggle(["datasets", "list", "--mine"], timeout=120)
    if rc != 0:  # the listing itself is never scanned for markers (sizes/ratings contain digits)
        log(f"credential check failed (exit {rc}): {out.strip()[:300]}")
        return 2
    # The target: Kaggle answers 403 (not 404) for a dataset that does not exist yet.
    rc, out = kaggle(["datasets", "status", dataset], timeout=120)
    state = "exists" if looks_ok(rc, out) else "not found yet (created on the first upload)"
    log(f"credentials ok; dataset {dataset} {state}")
    return 0


def _skip(name: str) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in SKIP)


def _place(src: Path, dst: Path) -> int:
    """Hard-link big files, copy small ones; return bytes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = src.stat().st_size
    if size >= LINK_MIN_BYTES:
        try:
            os.link(src, dst)
            return size
        except OSError:
            pass  # other filesystem / not permitted: copy instead
    shutil.copy2(src, dst)
    return size


def snapshot(root: Path, stage_results: Path) -> tuple[int, int]:
    """Build a consistent snapshot of root in stage_results; return (files, bytes)."""
    if stage_results.parent.exists():
        shutil.rmtree(stage_results.parent)
    stage_results.mkdir(parents=True)
    first, rest = [], []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith("_backup")]
        rel_dir = Path(dirpath).relative_to(root)
        for f in files:
            if _skip(f) or f == SNAPSHOT_FILE:
                continue
            rel = rel_dir / f
            is_done_marker = f == "metrics.json" or rel.parts[:2] == ("_queue", "done")
            (first if is_done_marker else rest).append(rel)
    n = nbytes = 0
    for rel in first + rest:  # done markers first: see module docstring
        try:
            nbytes += _place(root / rel, stage_results / rel)
            n += 1
        except FileNotFoundError:
            pass  # replaced or removed during the walk (e.g. an old epoch ckpt)
    (stage_results / SNAPSHOT_FILE).write_text(json.dumps(
        {"snapshot_unix": time.time(), "snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "account": os.environ.get("KAGGLE_USERNAME"), "tag": os.environ.get("ADVC_RUN_TAG"),
         "source": "backup", "files": n, "bytes": nbytes}))
    return n, nbytes


def upload(root: Path, dataset: str, stage: Path, message: str, keep_old: bool) -> bool:
    """Snapshot + upload one dataset version; True on success."""
    t0 = time.time()
    stage_results = stage / "results"
    try:
        n, nbytes = snapshot(root, stage_results)
    except Exception as exc:  # never let a backup problem stop the experiments
        log(f"snapshot failed: {exc!r}")
        shutil.rmtree(stage, ignore_errors=True)
        return False
    slug = dataset.split("/")[1]
    (stage / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug[:50], "id": dataset, "licenses": [{"name": "CC0-1.0"}]}))
    log(f"snapshot {n} files, {nbytes / 1e9:.2f} GB in {time.time() - t0:.0f}s; uploading")
    args = ["datasets", "version", "-p", str(stage), "-m", message, "--dir-mode", "zip"]
    if not keep_old:
        args.append("--delete-old-versions")
    rc, out = kaggle(args)
    ok = looks_ok(rc, out)
    if not ok:
        log(f"version failed (exit {rc}): {out.strip()[:300]}; trying create (first upload)")
        rc, out = kaggle(["datasets", "create", "-p", str(stage), "--dir-mode", "zip"])
        ok = looks_ok(rc, out)
    log(("uploaded" if ok else f"UPLOAD FAILED (exit {rc}): {out.strip()[:500]}")
        + f" | {time.time() - t0:.0f}s total")
    shutil.rmtree(stage, ignore_errors=True)
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="OWNER/SLUG of a private Kaggle dataset")
    ap.add_argument("--root", default=None, help="results root (default: $RESULTS_DIR)")
    ap.add_argument("--every-min", type=float, default=60.0)
    ap.add_argument("--stage", default="/kaggle/working/_backup_stage",
                    help="staging dir; must be on the same filesystem as the root for hard links")
    ap.add_argument("--keep-old-versions", action="store_true",
                    help="never delete dataset versions (default: hourly uploads keep old versions; the final "
                         "upload of a session deletes ALL older versions, including any hourly one another "
                         "account attached: such an account must re-select the latest version before its next commit)")
    ap.add_argument("--label", default="", help="text added to the version message")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="one upload, then exit")
    mode.add_argument("--check", action="store_true", help="only check credentials")
    args = ap.parse_args(argv)

    if args.dataset.count("/") != 1:
        log(f"--dataset must be OWNER/SLUG, got {args.dataset!r}")
        return 1
    if args.check or args.once:
        rc = check_credentials(args.dataset)
        if rc or args.check:
            return rc
    else:
        # Loop mode: the notebook ran --check just before; a transient API error here must not
        # kill the backup for the whole session (failed uploads are logged and retried next time).
        token_env()
    root = Path(args.root) if args.root else Path(resolve_results_root())
    stage = Path(args.stage)
    stop_file = stage.parent / "_backup_stop"

    def message() -> str:
        return f"{args.label} {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}".strip()

    if args.once:
        return 0 if upload(root, args.dataset, stage, message(), args.keep_old_versions) else 1

    if stop_file.exists():
        stop_file.unlink()
    log(f"loop: {root} -> {args.dataset} every {args.every_min:g} min; stop with {stop_file}")
    next_t = time.time() + args.every_min * 60
    while True:
        while time.time() < next_t and not stop_file.exists():
            time.sleep(10)
        final = stop_file.exists()
        # Old versions are deleted only by the final upload: another account may have attached one
        # of today's hourly versions as an input.
        upload(root, args.dataset, stage, message() + (" final" if final else ""),
               keep_old=args.keep_old_versions or not final)
        if final:
            stop_file.unlink(missing_ok=True)
            log("final upload done; exiting")
            return 0
        next_t = time.time() + args.every_min * 60


if __name__ == "__main__":
    sys.exit(main())
