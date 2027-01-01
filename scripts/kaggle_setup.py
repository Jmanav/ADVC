#!/usr/bin/env python
"""
scripts/kaggle_setup.py: idempotent per-session setup for the Kaggle notebooks.

    python scripts/kaggle_setup.py                                   # data + checks
    python scripts/kaggle_setup.py --restore /kaggle/input/advc-rev-results
    python scripts/kaggle_setup.py --restore /kaggle/input/a --restore /kaggle/input/b --allow-320

Steps (each prints what it did; nothing is deleted):
 1. GPUs: count / name / free memory (2x Tesla T4 expected). Device queries only.
 2. Library versions vs requirements.lock (warn only).
 3. Imagenette -> the directory configs/base.yaml expects (parent of
    dataset.imagenette.val_dir, i.e. /kaggle/working/imagenette2). Order: already
    there; a full-size `imagenette2/` (train+val) under /kaggle/input -> symlink;
    `imagenette2.tgz` -> extract. Only `imagenette2-320` found -> LOUD warning and
    nothing linked unless --allow-320 (the June runs used full-size imagenette2).
 4. TinyImageNet -> parent of dataset.tiny-imagenet.val_dir (/kaggle/working/tiny_if):
    if train_if/, val_if/, wnids.txt are missing, find tiny-imagenet-200/ (or the
    zip) under /kaggle/input and run scripts/prepare_tiny_imagenet.py --root SRC --out DIR.
 5. --restore DIR (repeatable): copy-merge into the RESULTS root, never overwriting a
    destination file that is as new or newer; lock / running / heartbeat files skipped.
 6. Fine-tuned TinyImageNet base deit_small_ft.pt -> the path models/loader.py
    resolves (<repo>/results/checkpoints/tiny-imagenet/base/deit_small_ft.pt):
    searched in the RESULTS root and /kaggle/input, then copied.
 7. July TinyImageNet legacy defended checkpoints ({at,atkd}_{fp32,int8}_epoch07.pt,
    {at,atkd}_int4_epoch07_full_model.pt): located and symlinked into
    --legacy-link-dir (default /kaggle/working/legacy_ckpts/tiny-imagenet/{at,atkd}/),
    OUTSIDE the results root so a results-dataset upload never follows them.
 8. Readiness table; also written to <root>/_setup/setup_report.json.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import results_io as rio  # noqa: E402
from utils.model_io import resolve_results_root  # noqa: E402

BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"
INPUT_ROOT = Path("/kaggle/input")
ALWAYS_SKIP = [rio.LOCK_FILE, rio.RUNNING_FILE, "heartbeat_*.json", "*.tmp", "*.partial"]
LEGACY_NAMES = [f"{d}_{p}_epoch07.pt" for d in ("at", "atkd") for p in ("fp32", "int8")] + \
               [f"{d}_int4_epoch07_full_model.pt" for d in ("at", "atkd")]
PRUNE = {"train", "val", "test", "images", "train_if", "val_if", "__pycache__", ".git"}


def _raw_cfg() -> dict:
    import yaml

    return yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))


def bounded_walk(root: Path, max_depth: int):
    """os.walk limited to max_depth, not descending into image-class trees."""
    if not root.is_dir():
        return
    base = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        depth = len(Path(dirpath).parts) - base
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d not in PRUNE and not d.startswith("n0")]
        yield Path(dirpath), dirnames, filenames


# ── 1-2: GPU and versions ─────────────────────────────────────────────────────

def check_gpus() -> dict:
    """GPU count/name/memory via torch (device queries only)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"ok": False, "msg": "CUDA not available (enable GPU T4 x2 in notebook settings)"}
        gpus = []
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            gpus.append({"index": i, "name": torch.cuda.get_device_name(i),
                         "free_gb": round(free / 1e9, 2), "total_gb": round(total / 1e9, 2)})
        ok = len(gpus) == 2 and all("T4" in g["name"] for g in gpus)
        msg = ", ".join(f"{g['index']}: {g['name']} {g['free_gb']}/{g['total_gb']} GB free" for g in gpus)
        if not ok:
            msg += "  (expected 2x Tesla T4)"
        return {"ok": ok, "msg": msg, "gpus": gpus}
    except Exception as exc:
        return {"ok": False, "msg": f"torch query failed: {exc!r}"}


def check_versions() -> dict:
    """Compare installed versions with requirements.lock pins (base version only)."""
    from importlib import metadata

    lock = REPO_ROOT / "requirements.lock"
    rows, warn = [], []
    if not lock.is_file():
        return {"ok": False, "msg": "requirements.lock not found", "rows": []}
    for line in lock.read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if "==" not in s:
            continue
        name, want = (t.strip() for t in s.split("==", 1))
        try:
            have = metadata.version(name)
        except Exception:
            have = None
        same = have is not None and have.split("+")[0] == want.split("+")[0]
        rows.append({"package": name, "pinned": want, "installed": have, "match": same})
        if not same:
            warn.append(f"{name} {have} != {want}")
    return {"ok": not warn, "msg": "all pins match" if not warn else "WARN: " + "; ".join(warn), "rows": rows}


# ── 3: Imagenette ─────────────────────────────────────────────────────────────

def _is_split_dir(p: Path) -> bool:
    return (p / "train").is_dir() and (p / "val").is_dir()


def setup_imagenette(raw: dict, allow_320: bool, search_depth: int) -> dict:
    """Make the base.yaml imagenette train/val dirs exist (see module docstring)."""
    blk = raw["dataset"]["imagenette"]
    target = Path(blk["val_dir"]).parent
    if Path(blk["val_dir"]).is_dir() and Path(blk["train_dir"]).is_dir():
        return {"ok": True, "msg": f"present: {target}", "path": str(target)}
    full_dirs, tgz, d320 = [], [], []
    for d, dirnames, files in bounded_walk(INPUT_ROOT, search_depth):
        if d.name == "imagenette2" and _is_split_dir(d):
            full_dirs.append(d)
        elif d.name.startswith("imagenette2-320") and _is_split_dir(d):
            d320.append(d)
        for f in files:
            if f == "imagenette2.tgz":
                tgz.append(d / f)
            elif f.startswith("imagenette2-320") and f.endswith((".tgz", ".tar.gz")):
                d320.append(d / f)
    target.parent.mkdir(parents=True, exist_ok=True)
    if full_dirs:
        src = full_dirs[0]
        if target.is_symlink() or target.exists():
            return {"ok": False, "msg": f"{target} exists but lacks train/ or val/; fix by hand (source {src})"}
        os.symlink(src, target, target_is_directory=True)
        return {"ok": True, "msg": f"symlinked {target} -> {src} (full-size imagenette2)", "path": str(target)}
    if tgz:
        print(f"[setup] extracting {tgz[0]} -> {target.parent} ...", flush=True)
        with tarfile.open(tgz[0], "r:*") as tf:
            first = tf.next()
            name0 = first.name[2:] if first is not None and first.name.startswith("./") else (
                first.name if first is not None else "")
            top = name0.split("/", 1)[0] if name0 else None
            if top != target.name:
                return {"ok": False, "msg": f"{tgz[0]} starts with {top!r}, expected {target.name}/; not extracted"}
            try:
                tf.extractall(target.parent, filter="data")  # py>=3.12 safe extraction
            except TypeError:
                tf.extractall(target.parent)
        ok = _is_split_dir(target)
        return {"ok": ok, "msg": f"extracted {tgz[0]} -> {target}" + ("" if ok else " (train/val missing!)"),
                "path": str(target)}
    if d320:
        bar = "!" * 78
        print(f"\n{bar}\n[setup] ONLY imagenette2-320 FOUND: {d320[0]}\n"
              f"        The June paper runs used FULL-SIZE imagenette2 (/kaggle/working/imagenette2).\n"
              f"        imagenette2-320 is a different, pre-resized dataset: results are NOT comparable.\n"
              f"        Attach adityakane/imagenette2 instead. (--allow-320 links it anyway.)\n{bar}\n",
              flush=True)
        if allow_320 and isinstance(d320[0], Path) and d320[0].is_dir():
            os.symlink(d320[0], target, target_is_directory=True)
            return {"ok": False, "msg": f"LINKED imagenette2-320 (NOT paper data): {target} -> {d320[0]}",
                    "path": str(target)}
        return {"ok": False, "msg": f"only imagenette2-320 found ({d320[0]}); not linked"}
    return {"ok": False, "msg": "imagenette2 not found under /kaggle/input (attach adityakane/imagenette2)"}


# ── 4: TinyImageNet ───────────────────────────────────────────────────────────

LOCAL_TINY = Path("/kaggle/working/tiny-imagenet-200")


def copy_tiny_local(src: Path, dst: Path, workers: int = 64) -> tuple[int, float]:
    """Copy wnids.txt, train/ and val/ of a read-only tiny-imagenet-200 tree to local disk.

    Reading ~110k small files through the /kaggle/input mount ran at ~27 img/s
    in the 2027-01-01 calibration (and RESULTS_LOG R-004), which made every
    TinyImageNet epoch loader-bound. Per-file latency dominates, so many threads
    copy in parallel. The bytes are identical: results do not change, only speed.
    Files are written as <name>.part and renamed, so a copied file is never partial.
    """
    t0 = time.time()
    pairs = []
    for sub in ("train", "val"):
        for dirpath, _dirs, files in os.walk(src / sub):
            rel = Path(dirpath).relative_to(src)
            (dst / rel).mkdir(parents=True, exist_ok=True)
            pairs += [(Path(dirpath) / f, dst / rel / f) for f in files]
    shutil.copyfile(src / "wnids.txt", dst / "wnids.txt")

    def one(pair: tuple[Path, Path]) -> None:
        s, d = pair
        if d.exists():
            return
        tmp = d.with_name(d.name + ".part")
        for attempt in range(4):  # the input mount can return transient I/O errors
            try:
                shutil.copyfile(s, tmp)
                os.replace(tmp, d)
                return
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(1.0 + attempt)

    print(f"[setup] {len(pairs)} files to copy", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(one, pairs), start=1):
            if i % 10000 == 0:
                el = time.time() - t0
                print(f"[setup]   {i}/{len(pairs)} files, {el:.0f}s ({i / max(el, 1e-9):.0f} files/s)", flush=True)
    return len(pairs), time.time() - t0


def setup_tiny(raw: dict, search_depth: int) -> dict:
    """Build tiny_if/{train_if,val_if,wnids.txt} with prepare_tiny_imagenet.py if missing."""
    blk = raw["dataset"]["tiny-imagenet"]
    out = Path(blk["val_dir"]).parent
    val, train = Path(blk["val_dir"]), Path(blk["train_dir"])
    wnids = Path(blk.get("wnids") or out / "wnids.txt")

    def ready() -> bool:
        return (val.is_dir() and train.is_dir() and wnids.is_file()
                and sum(1 for _ in val.iterdir()) >= 200 and sum(1 for _ in train.iterdir()) >= 200)

    if ready():
        return {"ok": True, "msg": f"present: {out}", "path": str(out)}
    src = None
    zips = []
    for d, dirnames, files in bounded_walk(INPUT_ROOT, search_depth):
        if (d / "wnids.txt").is_file() and (d / "train").is_dir() and (d / "val").is_dir():
            src = d
            break
        zips += [d / f for f in files if f == "tiny-imagenet-200.zip"]
    if src is None and zips:
        dest = Path("/kaggle/working")
        print(f"[setup] extracting {zips[0]} -> {dest} ...", flush=True)
        with zipfile.ZipFile(zips[0]) as zf:
            zf.extractall(dest)
        cand = dest / "tiny-imagenet-200"
        src = cand if (cand / "wnids.txt").is_file() else None
    if src is None:
        return {"ok": False, "msg": "tiny-imagenet-200 (wnids.txt + train/ + val/) not found under /kaggle/input"}
    if str(src).startswith(str(INPUT_ROOT)):
        print(f"[setup] copying {src} -> {LOCAL_TINY} (parallel; the input mount is slow per file) ...", flush=True)
        n, secs = copy_tiny_local(src, LOCAL_TINY)
        print(f"[setup] copied {n} files in {secs:.0f}s ({n / max(secs, 1e-9):.0f} files/s)", flush=True)
        src = LOCAL_TINY
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "prepare_tiny_imagenet.py"), "--root", str(src),
           "--out", str(out)]
    print(f"[setup] $ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO_ROOT))
    ok = r.returncode == 0 and ready()
    return {"ok": ok, "msg": f"prepared {out} from {src}" if ok else f"prepare failed (exit {r.returncode})",
            "path": str(out)}


# ── 5: restore ────────────────────────────────────────────────────────────────

def _skip_file(name: str, rel: Path, pats: list[str], exclude: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in pats) or any(fnmatch.fnmatch(str(rel), p) for p in exclude)


def _epochs_done(run: Path) -> int:
    """Number of epoch lines in a training run's epochs.jsonl (0 if none): progress of an unfinished run."""
    try:
        return sum(1 for ln in (run / "epochs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    except OSError:
        return 0


def restore(srcs: list[str], root: Path, exclude: list[str]) -> dict:
    """Merge results trees into root, run directory by run directory.

    srcs are given oldest snapshot first (several accounts may each contribute one).
    A run directory is <exp_id>/<run_name>/ and is always taken WHOLE from one source:
      * a finished run (metrics.json present) is never replaced by an unfinished copy;
      * between two unfinished copies the one with more epochs in epochs.jsonl wins,
        ties go to the later (newer) source;
      * between two finished copies the first one is kept.
    So a done marker can never end up next to another source's stale checkpoint.
    Files outside run directories (_queue/, _calibration/, tables/ ...) are copied
    file by file, a later source overwriting an earlier one.
    """
    if not srcs:
        return {"ok": True, "msg": "no --restore given"}
    pats = ALWAYS_SKIP + list(exclude)
    runs_taken = runs_kept = files = skipped = 0
    nbytes = 0
    missing = []
    for s in srcs:
        sp = Path(s)
        if not sp.is_dir():
            missing.append(s)
            continue
        # A results dataset may contain the root itself as a top folder ("results/").
        if (sp / "results").is_dir() and not any((sp / x).exists() for x in ("_queue", "_calibration")):
            print(f"[setup] note: {sp} contains results/; restoring from {sp / 'results'}", flush=True)
            sp = sp / "results"
        run_rels: set[Path] = set()
        for exp in sorted(p for p in sp.iterdir() if p.is_dir() and not p.name.startswith("_") and p.name != "tables"):
            for run in sorted(p for p in exp.iterdir() if p.is_dir()):
                rel = run.relative_to(sp)
                run_rels.add(rel)
                dst = root / rel
                s_done, d_done = (run / "metrics.json").is_file(), (dst / "metrics.json").is_file()
                if dst.exists():
                    if d_done or (not s_done and _epochs_done(dst) > _epochs_done(run)):
                        runs_kept += 1
                        continue
                    shutil.rmtree(dst)
                for dirpath, _dirs, fnames in os.walk(run):
                    for f in fnames:
                        src_f = Path(dirpath) / f
                        frel = src_f.relative_to(sp)
                        if _skip_file(f, frel, pats, exclude):
                            skipped += 1
                            continue
                        (root / frel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_f, root / frel)
                        nbytes += src_f.stat().st_size
                runs_taken += 1
        for dirpath, dirs, fnames in os.walk(sp):
            rel_dir = Path(dirpath).relative_to(sp)
            dirs[:] = [d for d in dirs if rel_dir / d not in run_rels]
            for f in fnames:
                frel = rel_dir / f
                if _skip_file(f, frel, pats, exclude):
                    skipped += 1
                    continue
                (root / frel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(dirpath) / f, root / frel)
                files += 1
                nbytes += (Path(dirpath) / f).stat().st_size
    ok = not missing
    msg = (f"{len(srcs) - len(missing)} source(s): took {runs_taken} run dirs, kept {runs_kept} existing, "
           f"{files} other files, {nbytes / 1e9:.2f} GB; skipped {skipped} lock/tmp")
    if missing:
        msg += f"; NOT FOUND: {missing}"
    return {"ok": ok, "msg": msg}


# ── 6: fine-tuned base ────────────────────────────────────────────────────────

def finetuned_target(raw: dict) -> Path:
    """Path models/loader.py:_resolve_finetuned_path() checks under the repo root."""
    p = Path(raw["dataset"]["tiny-imagenet"]["finetuned_base"])
    return REPO_ROOT / (p.parent.parent / "tiny-imagenet" / p.parent.name / p.name)


def setup_finetuned(raw: dict, root: Path, search_depth: int) -> dict:
    """Copy deit_small_ft.pt to the loader's path if it is not there yet."""
    target = finetuned_target(raw)
    name = target.name
    if target.is_file():
        return {"ok": True, "msg": f"present: {target}", "path": str(target)}
    cands = [root / "checkpoints" / "tiny-imagenet" / "base" / name]
    for base in (root, INPUT_ROOT):
        for d, _dn, files in bounded_walk(base, search_depth):
            if name in files:
                cands.append(d / name)
    cands = [c for c in cands if c.is_file()]
    pref = [c for c in cands if "tiny-imagenet" in str(c)] or cands
    if not pref:
        return {"ok": False, "msg": f"{name} not found in {root} or /kaggle/input (TinyImageNet runs will exit 3)"}
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pref[0], target)
    msg = f"copied {pref[0]} -> {target}"
    if len({c.stat().st_size for c in pref}) > 1:
        msg += f"  (WARNING: {len(pref)} candidates with different sizes: {[str(c) for c in pref]})"
    return {"ok": True, "msg": msg, "path": str(target), "source": str(pref[0])}


# ── 7: legacy July checkpoints ────────────────────────────────────────────────

def setup_legacy(root: Path, link_dir: Path, search_depth: int) -> dict:
    """Locate the 6 July TinyImageNet epoch-7 checkpoints and symlink them."""
    found: dict = {}
    for base in (INPUT_ROOT, root):
        for d, _dn, files in bounded_walk(base, search_depth):
            if "tiny-imagenet" not in str(d):
                continue
            for f in files:
                if f in LEGACY_NAMES and f not in found:
                    found[f] = d / f
    rows = {}
    for f in LEGACY_NAMES:
        src = found.get(f)
        if src is None:
            rows[f] = None
            continue
        sub = "atkd" if f.startswith("atkd_") else "at"
        dst = link_dir / sub / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.symlink(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        rows[f] = {"source": str(src), "link": str(dst)}
    n = sum(1 for v in rows.values() if v)
    for f, v in rows.items():
        print(f"[setup] legacy {f:<34} {v['link'] + '  <- ' + v['source'] if v else 'NOT FOUND'}", flush=True)
    return {"ok": n == len(LEGACY_NAMES), "msg": f"{n}/{len(LEGACY_NAMES)} found; links under {link_dir}",
            "files": rows, "link_dir": str(link_dir)}


# ── main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    """Run all setup steps; print the readiness table. Exit 0 always (it is a report)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--restore", action="append", default=[], help="results dataset dir to merge (repeatable)")
    ap.add_argument("--restore-exclude", action="append", default=[],
                    help="fnmatch pattern (file name or relative path) not to restore, e.g. '*epoch0[1-6]*'")
    ap.add_argument("--allow-320", action="store_true", help="link imagenette2-320 if that is all there is")
    ap.add_argument("--out", default=None, help="results root (default resolve_results_root())")
    ap.add_argument("--legacy-link-dir", default="/kaggle/working/legacy_ckpts/tiny-imagenet")
    ap.add_argument("--search-depth", type=int, default=5)
    ap.add_argument("--skip-data", action="store_true", help="skip steps 3-4")
    ap.add_argument("--data", default="all", choices=("all", "imagenette", "tiny"),
                    help="prepare only this dataset (multi-account split)")
    args = ap.parse_args(argv)

    root = Path(args.out).expanduser().resolve() if args.out else resolve_results_root()
    root.mkdir(parents=True, exist_ok=True)
    raw = _raw_cfg()
    steps: dict = {}

    def step(name: str, fn, *a) -> None:
        print(f"\n[setup] == {name} ==", flush=True)
        try:
            steps[name] = fn(*a)
        except Exception as exc:  # report, keep going
            import traceback

            traceback.print_exc()
            steps[name] = {"ok": False, "msg": f"{type(exc).__name__}: {exc}"}
        print(f"[setup] {name}: {'OK ' if steps[name].get('ok') else 'NO '} {steps[name].get('msg')}", flush=True)

    step("gpus", check_gpus)
    step("versions", check_versions)
    if not args.skip_data and args.data in ("all", "imagenette"):
        step("imagenette", setup_imagenette, raw, args.allow_320, args.search_depth)
    if not args.skip_data and args.data in ("all", "tiny"):
        step("tiny-imagenet", setup_tiny, raw, args.search_depth)
    step("restore", restore, args.restore, root, args.restore_exclude)
    step("finetuned_base", setup_finetuned, raw, root, args.search_depth + 2)
    step("legacy_ckpts", setup_legacy, root, Path(args.legacy_link_dir), args.search_depth + 2)

    usage = shutil.disk_usage("/kaggle/working" if Path("/kaggle/working").is_dir() else str(root))
    steps["disk"] = {"ok": usage.free > 5e9, "msg": f"{usage.free / 1e9:.1f} GB free of {usage.total / 1e9:.1f} GB"}
    print("\n" + "=" * 100)
    print(f"READINESS  (results root: {root}; RESULTS_DIR={os.environ.get('RESULTS_DIR')})")
    print("=" * 100)
    for name, r in steps.items():
        print(f"  {'OK ' if r.get('ok') else 'NO '} {name:<16} {r.get('msg')}")
    print("=" * 100)
    if not os.environ.get("RESULTS_DIR"):
        print(f"Tip: os.environ['RESULTS_DIR'] = '{root}' in the notebook before launching run_queue.py.")
    rio.write_json_atomic(root / "_setup" / "setup_report.json",
                          {"time_utc": rio.utc_now(), "root": str(root), "steps": steps})
    return 0


if __name__ == "__main__":
    sys.exit(main())
