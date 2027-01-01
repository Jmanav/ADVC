"""
utils/results_index.py

Read-only index of the revision results tree (CPU only: json, numpy, pandas).

Layout written by scripts/evaluate.py, scripts/train_defense.py,
scripts/efficiency.py and scripts/grad_sanity.py (via utils/results_io.py):

    <root>/<exp_id>/<run_name>/metrics.json   finished run
    <root>/<exp_id>/<run_name>/failed.json    failed run (no metrics.json)
    <root>/<exp_id>/<run_name>/preds.npz      eval runs: indices, labels, clean_pred, adv_pred, ...
    <root>/<exp_id>/<run_name>/epochs.jsonl   train runs: one JSON object per epoch
    <root>/<exp_id>/<run_name>/grads.npz      grad_sanity cosine runs
    <root>/<exp_id>/<run_name>/losses.npz     grad_sanity pgdloss runs

`build_index(root)` walks the tree and returns one DataFrame row per run dir:
the metrics.json (or failed.json) flattened with "." separators, except the
bulky `config` and `env_info` blocks, which are kept as raw dicts in columns of
the same name. On top of the raw columns it adds CANONICAL columns (no dots),
each coalesced from a list of candidate raw keys (`CANON` below). Every reader
in the repo (stats.py, make_tables.py) goes through these canonical names, so
if a writer renames a key only `CANON` has to change.

All readers are defensive: a missing key gives NaN/None, never an exception.
Nothing here computes or fills a result; it only reads files written by scripts.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

# ── File names inside a run dir ───────────────────────────────────────────────
METRICS_FILE = "metrics.json"
FAILED_FILE = "failed.json"
PREDS_FILE = "preds.npz"
EPOCHS_FILE = "epochs.jsonl"
GRADS_FILE = "grads.npz"
LOSSES_FILE = "losses.npz"
CKPT_FILE = "ckpt_last.pt"

# Top-level dirs under the root that are outputs of the readers, not runs.
NON_RUN_DIRS = {"E8_stats", "tables", "checkpoints", "runs", "figures"}

# Blocks kept as raw dicts (not flattened into columns).
RAW_BLOCKS = ("config", "env_info", "env")

# ── Experiment ids (single place; stats.py and make_tables.py import these) ───
EXP = {
    "E0": "E0_repro",
    "E1": "E1_clean",
    "E2": "E2_main",
    "E2_legacy": "E2_legacy",   # July TinyImageNet checkpoints: make_tables --check-legacy only, no table
    "E3": "E3_efficiency",
    "E4a": "E4a_cosine",
    "E4b": "E4b_pgdloss",
    "E4c": "E4c_transfer",
    "E4d": "E4d_logits",
    "E5": "E5_sweep",
    "E6": "E6_patch_fixed",
    "E7": "E7_combined",
    "E8": "E8_stats",
    "R0": "R0_train",
    "T1_train": "T1_co_ablation",
    "T2_train": "T2_robust_teacher_train",
    "T2_eval": "T2_robust_teacher_eval",
    "T3_train": "T3_pgd_at_train",
    "T3_eval": "T3_pgd_at_eval",
    "T4_train": "T4_seeds_train",
    "T4_eval": "T4_seeds_eval",
}

# ── Canonical columns: name -> candidate raw (flattened) keys, first hit wins ─
# Verified against the writers on disk (2026-12-30):
#   scripts/evaluate.py   top-level dataset/precision/defense/attack, spec.*,
#                         attack_params.*, subset.*, checkpoint.{path,file_sha256,meta.*},
#                         restrict10.*, transfer.{source.*,white_box}; vars(args) under args.*
#                         (args.dataset may be "tiny", args.eps a raw string, so args.* come last).
#   defenses/train_v2.py  metrics.json has NO top-level identity: it lives in the raw
#                         `config` block (= checkpoint meta): config.{dataset, precision,
#                         defense, recipe_name, recipe.*, train_seed, data_seed, teacher.kind,
#                         teacher_sha256, exp_id, run_name}; smoke under signature.smoke.
#                         "config.*" candidates are looked up in a flattened view of that
#                         block (the block itself stays raw, see RAW_BLOCKS).
#   scripts/efficiency.py, scripts/grad_sanity.py: top-level dataset/precision/defense.
CANON: dict[str, list[str]] = {
    "exp_id": ["exp_id", "config.exp_id"],
    "run_name": ["run_name", "config.run_name"],
    "dataset": ["dataset", "spec.dataset", "checkpoint.meta.dataset", "config.dataset", "args.dataset"],
    "precision": ["precision", "checkpoint.meta.precision", "config.precision", "args.precision"],
    "defense": ["defense", "checkpoint.meta.defense", "config.defense", "args.defense"],
    "attack": ["attack", "spec.attack", "attack_params.name", "args.attack"],
    "eps": ["spec.eps", "attack_params.eps", "attack_params.pgd.eps", "args.eps"],
    "steps": ["spec.steps", "attack_params.steps", "attack_params.pgd.steps", "args.steps"],
    "alpha": ["spec.alpha", "attack_params.alpha", "attack_params.pgd.alpha", "args.alpha"],
    "patch_steps": ["spec.patch_steps", "attack_params.patch.steps", "args.patch_steps"],
    "batch_size": ["spec.batch_size", "attack_params.batch_size", "batch_size", "args.batch_size"],
    "subset_arg": ["spec.subset", "args.subset"],
    "subset_kind": ["subset.kind"],
    "subset_n": ["subset.n", "n_images"],
    "subset_sha": ["subset.sha256_indices_labels", "subset.sha256"],
    "patch_loc": ["spec.patch_loc", "attack_params.location", "attack_params.patch.location", "args.patch_loc"],
    "patch_offset": ["spec.patch_offset", "attack_params.offset", "attack_params.patch.offset",
                     "args.patch_offset"],
    "combined_project_clean": ["spec.project_clean", "attack_params.project_clean",
                               "args.combined_project_clean"],
    "data_seed": ["spec.data_seed", "subset.data_seed", "data_seed", "checkpoint.meta.data_seed",
                  "config.data_seed", "args.data_seed"],
    "attack_seed": ["spec.attack_seed", "attack_seed", "args.attack_seed"],
    "source_precision": ["transfer.source.precision", "args.source_precision"],
    "source_defense": ["transfer.source.defense", "args.source_defense"],
    "source_ckpt": ["transfer.source.ckpt", "args.source_ckpt"],
    "source_attack": ["transfer.source.attack", "args.source_attack"],
    "transfer_white_box": ["transfer.white_box"],
    "smoke": ["spec.smoke", "smoke", "signature.smoke", "args.smoke"],
    "recipe": ["checkpoint.meta.recipe_name", "config.recipe_name", "args.recipe"],
    "train_seed": ["checkpoint.meta.train_seed", "config.train_seed", "args.train_seed"],
    "train_attack": ["checkpoint.meta.recipe.train_attack", "config.recipe.train_attack",
                     "args.train_attack"],
    # epsilon the defended model was TRAINED at (T3 trains at 4/255 and 8/255; evals may differ).
    "train_eps": ["checkpoint.meta.eps", "config.eps"],
    "teacher": ["checkpoint.meta.teacher.kind", "config.teacher.kind", "args.teacher"],
    "teacher_sha": ["checkpoint.meta.teacher_sha256", "config.teacher_sha256"],
    "ckpt_path": ["checkpoint.path", "checkpoint_last", "args.ckpt"],
    "ckpt_sha": ["checkpoint.file_sha256", "checkpoint.sha256"],
    # evaluate.py / efficiency.py / grad_sanity.py: utils.model_io format of the defended
    # checkpoint ("advc_slim_v1" | "legacy_state_dict" | "legacy_full_model" | "none").
    "ckpt_format": ["checkpoint.format"],
    "n_images": ["n_images", "subset.n"],
    "clean_acc": ["clean_acc"],
    "robust_acc": ["robust_acc"],
    "asr_all": ["asr_all"],
    "asr_on_correct": ["asr_on_correct"],
    "gap": ["gap"],
    "n_initially_correct": ["n_initially_correct"],
    "max_linf_pixel": ["max_linf_pixel"],
    "r10_clean_acc": ["restrict10.clean_acc"],
    "r10_robust_acc": ["restrict10.robust_acc"],
    "r10_asr_all": ["restrict10.asr_all"],
    "r10_asr_on_correct": ["restrict10.asr_on_correct"],
    "r10_gap": ["restrict10.gap"],
}

# Columns that identify an attack configuration (beyond dataset/precision/defense).
ATTACK_CFG_COLS: list[str] = [
    "attack", "eps", "steps", "alpha", "patch_steps", "batch_size", "subset_arg", "subset_n",
    "patch_loc", "patch_offset", "combined_project_clean", "source_precision", "source_defense",
    "source_attack",
]

# Canonical value aliases (CLI tags → one spelling).
DATASET_ALIASES = {"tiny": "tiny-imagenet", "tinyimagenet": "tiny-imagenet",
                   "tiny-imagenet": "tiny-imagenet", "imagenette": "imagenette"}
DEFENSE_ALIASES = {"atkd": "at_kd", "at_kd": "at_kd", "at+kd": "at_kd", "at-kd": "at_kd",
                   "at": "at", "none": "none"}

# Short exp-id spellings (e.g. the examples in evaluate.py / train_defense.py use
# "--exp-id E2", "R0", "T2") → the canonical names in EXP. T2/T3/T4 hold both
# train and eval runs, told apart by `kind`. The raw value is kept in exp_id_raw.
EXP_ALIASES: dict[str, str] = {
    "E0": "E0_repro", "E1": "E1_clean", "E2": "E2_main", "E3": "E3_efficiency",
    "E4a": "E4a_cosine", "E4b": "E4b_pgdloss", "E4c": "E4c_transfer", "E4d": "E4d_logits",
    "E5": "E5_sweep", "E6": "E6_patch_fixed", "E7": "E7_combined", "R0": "R0_train",
    "T1": "T1_co_ablation",
}
EXP_KIND_ALIASES: dict[str, tuple[str, str]] = {   # short id -> (train exp_id, eval exp_id)
    "T2": ("T2_robust_teacher_train", "T2_robust_teacher_eval"),
    "T3": ("T3_pgd_at_train", "T3_pgd_at_eval"),
    "T4": ("T4_seeds_train", "T4_seeds_eval"),
}

# Columns that identify the defended model (train identity). `teacher`/`teacher_sha`
# are compared only between two AT+KD runs (AT has no teacher).
TRAIN_ID_COLS: list[str] = ["recipe", "train_seed", "teacher", "teacher_sha", "train_attack"]
TEACHER_COLS = ("teacher", "teacher_sha")

# Candidate keys inside one epochs.jsonl record (defenses/train_v2.py: epoch 0 =
# pre-training baseline; held-out metrics under "heldout"; LR at lr_start/lr_end).
EPOCH_KEYS: dict[str, list[str]] = {
    "epoch": ["epoch"],
    "lr": ["lr_end", "lr_start", "lr"],
    "train_loss": ["loss", "train_loss"],
    "train_adv_acc": ["train_acc_adv", "train_adv_acc"],
    "holdout_clean": ["heldout.clean_acc", "holdout_clean_acc"],
    "holdout_fgsm": ["heldout.fgsm_acc", "holdout_fgsm_acc"],
    "holdout_pgd": ["heldout.pgd_acc", "holdout_pgd_acc"],
    "holdout_n": ["heldout.n", "holdout_n"],
    "wall": ["wall_s", "train_wall_s"],
    "flags": ["flags"],
}

# Prediction-array names in preds.npz, per prediction rule.
PRED_RULES: dict[str, tuple[str, str]] = {
    "full": ("clean_pred", "adv_pred"),      # argmax over all logits (paper default)
    "r10": ("clean_pred10", "adv_pred10"),   # Imagenette: argmax over the 10 Imagenette logits
}


# ── Results root ──────────────────────────────────────────────────────────────

def default_root(root: str | os.PathLike | None = None) -> Path:
    """Resolve the results root.

    Order: explicit `root`; utils.model_io.resolve_results_root() if importable;
    else the rule of configs/revision.yaml `results.root_env` (env var, default
    RESULTS_DIR), then /kaggle/working/results if /kaggle exists, else ./results.

    Args:
        root: Explicit root, or None.

    Returns:
        Path of the results root (may not exist yet).
    """
    if root is not None:
        return Path(root)
    try:  # keep one implementation when it exists
        from utils.model_io import resolve_results_root  # type: ignore

        return Path(resolve_results_root())
    except Exception:  # noqa: BLE001 — model_io may need a GPU stack; fall back
        pass
    env_name = "RESULTS_DIR"
    try:
        import yaml

        with open(REPO_ROOT / "configs" / "revision.yaml", "r", encoding="utf-8") as f:
            env_name = (yaml.safe_load(f).get("results") or {}).get("root_env", env_name)
    except Exception:  # noqa: BLE001
        pass
    if os.environ.get(env_name):
        return Path(os.environ[env_name])
    if Path("/kaggle").exists():
        return Path("/kaggle/working/results")
    return Path("results")


# ── Small helpers ─────────────────────────────────────────────────────────────

def _hashable(v: Any) -> Any:
    """Lists → tuples (recursively) so values can be grouped / compared."""
    if isinstance(v, list):
        return tuple(_hashable(x) for x in v)
    return v


def flatten(d: dict, prefix: str = "", skip: Iterable[str] = RAW_BLOCKS) -> dict:
    """Flatten nested dicts with "." separators; `skip` top-level keys are kept raw."""
    out: dict = {}
    skip = set(skip) if not prefix else set()
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if k in skip:
            out[key] = v
        elif isinstance(v, dict):
            out.update(flatten(v, key + ".", skip=()))
        else:
            out[key] = _hashable(v)
    return out


def is_missing(v: Any) -> bool:
    """True for None / NaN / pandas NA."""
    if v is None:
        return True
    try:
        return bool(pd.isna(v)) if not isinstance(v, (tuple, list, dict, np.ndarray)) else False
    except (TypeError, ValueError):
        return False


def truthy(v: Any) -> bool:
    """Robust boolean of a JSON value (True, "true", 1 ...); missing → False."""
    if is_missing(v):
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y")
    return bool(v)


def _read_json(path: Path) -> dict | None:
    """Read a JSON file; None (with a printed note) when unreadable."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {"_value": obj}
    except Exception as e:  # noqa: BLE001
        print(f"[results_index] WARNING: cannot read {path}: {e}")
        return None


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    """Read a JSON-lines file; bad lines are skipped with a note."""
    out: list[dict] = []
    p = Path(path)
    if not p.is_file():
        return out
    with open(p, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[results_index] WARNING: {p}:{i} not JSON ({e}); skipped")
    return out


def epoch_value(rec: dict, name: str) -> Any:
    """Value of logical epoch field `name` (see EPOCH_KEYS) from one epochs.jsonl record."""
    flat = flatten(rec, skip=())
    for k in EPOCH_KEYS.get(name, [name]):
        if k in flat and not is_missing(flat[k]):
            return flat[k]
    return None


def load_npz(path: str | os.PathLike) -> dict[str, np.ndarray] | None:
    """Load an .npz into a plain dict (no pickles); None if absent/unreadable."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception as e:  # noqa: BLE001
        print(f"[results_index] WARNING: cannot read {p}: {e}")
        return None


def _coalesce(flat: dict, keys: list[str]) -> Any:
    """First non-missing value among `keys` in `flat`."""
    for k in keys:
        if k in flat and not is_missing(flat[k]):
            return flat[k]
    return None


ARGV_FLAGS = {"--dataset": "dataset", "--precision": "precision", "--defense": "defense",
              "--attack": "attack", "--eps": "eps", "--recipe": "recipe", "--train-seed": "train_seed"}


def _canon_from_argv(argv: Any) -> dict:
    """Canonical fields recovered from a failed run's argv (failed.json extra.argv),
    so a failed cell can be told apart from a cell that was never run."""
    out: dict = {}
    if not isinstance(argv, (list, tuple)):
        return out
    argv = [str(a) for a in argv]
    for i, a in enumerate(argv):
        key, val = a, None
        if "=" in a and a.startswith("--"):
            key, val = a.split("=", 1)
        elif i + 1 < len(argv):
            val = argv[i + 1]
        if key in ARGV_FLAGS and val is not None and not val.startswith("--"):
            name = ARGV_FLAGS[key]
            if name == "eps":
                try:
                    num, _, den = val.partition("/")
                    val = float(num) / float(den) if den else float(num)
                except ValueError:
                    continue
            elif name == "train_seed":
                try:
                    val = int(val)
                except ValueError:
                    continue
            out[name] = val
    if "defense" not in out and any(str(a).endswith(("evaluate.py", "efficiency.py", "grad_sanity.py"))
                                    for a in argv):
        out["defense"] = "none"
    return out


def _canon_from_run_name(name: str) -> dict:
    """dataset / precision / defense (and attack for eval names) from a deterministic
    run name <ds>_<precision>_<defense>_<rest> (evaluate.py, train_defense.py,
    efficiency.py, grad_sanity.py). Used only to classify failed runs."""
    tok = name.split("_")
    out: dict = {}
    if len(tok) >= 3 and tok[0] in DATASET_ALIASES and tok[1] in ("fp32", "int8", "int4"):
        out["dataset"] = DATASET_ALIASES[tok[0]]
        out["precision"] = tok[1]
        out["defense"] = DEFENSE_ALIASES.get(tok[2], tok[2])
        if len(tok) >= 4 and tok[3] in ("clean", "fgsm", "pgd", "patch", "combined", "transfer"):
            out["attack"] = tok[3]
    if tok and tok[-1] == "smoke":
        out["smoke"] = True
    return out


def _norm_attack(a: Any) -> Any:
    """Lower-case attack names; 'none'/'clean' kept distinct as written."""
    return a.lower() if isinstance(a, str) else a


# ── Index ─────────────────────────────────────────────────────────────────────

def _iter_run_dirs(root: Path) -> Iterable[Path]:
    """Yield every directory under root holding metrics.json or failed.json."""
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        p = Path(dirpath)
        rel = p.relative_to(root).parts
        if rel and (rel[0] in NON_RUN_DIRS or rel[0].startswith("_")):  # _queue, _calibration ...
            dirnames[:] = []
            continue
        if METRICS_FILE in filenames or FAILED_FILE in filenames:
            yield p
            dirnames[:] = []  # a run dir has no nested runs


def build_index(root: str | os.PathLike | None = None, include_failed: bool = True) -> pd.DataFrame:
    """Load every run under `root` into a DataFrame.

    Columns: raw flattened keys, raw `config` / `env_info` dicts, the canonical
    columns of CANON, and bookkeeping columns:
        run_dir (absolute str), run_rel (posix path relative to root),
        status ("ok" | "failed"), has_failed_json, mtime,
        metrics_path, failed_path, preds_path, epochs_path, grads_path,
        losses_path, ckpt_file (None when the file is absent),
        kind ("eval" | "train" | "other"), is_smoke (bool).

    Args:
        root: Results root (default: default_root()).
        include_failed: Keep rows for runs with only failed.json.

    Returns:
        DataFrame (possibly empty, but always with the canonical columns).
    """
    root = default_root(root)
    rows: list[dict] = []
    for rd in _iter_run_dirs(root):
        mpath, fpath = rd / METRICS_FILE, rd / FAILED_FILE
        status = "ok" if mpath.is_file() else "failed"
        if status == "failed" and not include_failed:
            continue
        obj = _read_json(mpath if status == "ok" else fpath)
        if obj is None:
            obj = {}
            status = "unreadable"
        flat = flatten(obj)
        rel = rd.relative_to(root).as_posix()
        parts = rel.split("/")
        row = dict(flat)
        view = dict(flat)  # + flattened config block, for "config.*" candidates only
        if isinstance(obj.get("config"), dict):
            view.update(flatten({"config": obj["config"]}, skip=()))
        for name, keys in CANON.items():
            row[name] = _coalesce(view, keys)
        if status != "ok":  # failed.json carries only argv: recover the cell identity from it
            argv = (obj.get("extra") or {}).get("argv") if isinstance(obj.get("extra"), dict) else None
            for k, v in _canon_from_argv(argv).items():
                if is_missing(row.get(k)):
                    row[k] = v
            if isinstance(argv, list) and "--smoke" in argv:
                row["smoke"] = True
        if is_missing(row.get("exp_id")):
            row["exp_id"] = parts[0] if len(parts) >= 2 else None
        if is_missing(row.get("run_name")):
            row["run_name"] = parts[-1]
        if status != "ok":
            for k, v in _canon_from_run_name(str(row["run_name"])).items():
                if is_missing(row.get(k)):
                    row[k] = v
        row["attack"] = _norm_attack(row.get("attack"))
        for col, aliases in (("dataset", DATASET_ALIASES), ("defense", DEFENSE_ALIASES)):
            v = row.get(col)
            if isinstance(v, str):
                row[col] = aliases.get(v.strip().lower(), v)
        f = lambda name: str(rd / name) if (rd / name).is_file() else None  # noqa: E731
        row.update({
            "run_dir": str(rd), "run_rel": rel, "status": status,
            "has_failed_json": fpath.is_file(),
            "mtime": (mpath if mpath.is_file() else fpath).stat().st_mtime,
            "metrics_path": f(METRICS_FILE), "failed_path": f(FAILED_FILE),
            "preds_path": f(PREDS_FILE), "epochs_path": f(EPOCHS_FILE),
            "grads_path": f(GRADS_FILE), "losses_path": f(LOSSES_FILE),
            "ckpt_file": f(CKPT_FILE),
        })
        row["is_smoke"] = truthy(row.get("smoke"))
        raw_exp = str(row.get("exp_id") or "")
        if row["epochs_path"] or row["ckpt_file"] or raw_exp.endswith("_train") \
                or raw_exp in (EXP["R0"], EXP["T1_train"], "R0", "T1"):
            row["kind"] = "train"
        elif not is_missing(row.get("clean_acc")) or not is_missing(row.get("robust_acc")):
            row["kind"] = "eval"
        else:
            row["kind"] = "other"
        row["exp_id_raw"] = row.get("exp_id")
        if raw_exp in EXP_ALIASES:
            row["exp_id"] = EXP_ALIASES[raw_exp]
        elif raw_exp in EXP_KIND_ALIASES:
            row["exp_id"] = EXP_KIND_ALIASES[raw_exp][0 if row["kind"] == "train" else 1]
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in list(CANON) + ["run_dir", "run_rel", "status", "kind", "is_smoke", "mtime",
                            "preds_path", "epochs_path", "grads_path", "losses_path",
                            "metrics_path", "failed_path", "has_failed_json", "config"]:
        if c not in df.columns:
            df[c] = None
    return df


# ── Queries ───────────────────────────────────────────────────────────────────

def _eq_mask(series: pd.Series, v: Any) -> pd.Series:
    """Element-wise equality tolerant to float rounding and list/tuple values."""
    if isinstance(v, float) and not isinstance(v, bool):
        num = pd.to_numeric(series, errors="coerce")
        return pd.Series(np.isclose(num.to_numpy(dtype=float), v, rtol=1e-6, atol=1e-9),
                         index=series.index) & num.notna()
    v = _hashable(v)
    return series.map(lambda x: _hashable(x) == v if not is_missing(x) else False)


def find(df: pd.DataFrame, where: dict | None = None, **filters: Any) -> pd.DataFrame:
    """Filter rows. Each filter value may be:
        None            → column is missing / NaN
        callable        → applied per value, truthy keeps the row
        list or set     → value in the collection (floats compared with isclose)
        anything else   → equality (floats with isclose, lists == tuples)
    `where` takes the same pairs for column names that are not valid keywords
    (e.g. "args.eps"). A filter on an absent column keeps no rows unless the
    value is None.

    Returns:
        Filtered copy of df.
    """
    allf = dict(where or {})
    allf.update(filters)
    mask = pd.Series(True, index=df.index)
    for col, v in allf.items():
        if col not in df.columns:
            if v is None:
                continue
            return df.iloc[0:0].copy()
        s = df[col]
        if v is None:
            m = s.map(is_missing)
        elif callable(v):
            m = s.map(lambda x, fn=v: bool(fn(x)))
        elif isinstance(v, (list, set, frozenset)):
            m = pd.Series(False, index=df.index)
            for item in v:
                m |= s.map(is_missing) if item is None else _eq_mask(s, item)
        else:
            m = _eq_mask(s, v)
        mask &= m.fillna(False).astype(bool)
    return df[mask].copy()


def eval_runs(df: pd.DataFrame, include_smoke: bool = False) -> pd.DataFrame:
    """Finished evaluation runs (status ok, kind eval), smoke runs excluded by default."""
    out = df[(df["status"] == "ok") & (df["kind"] == "eval")]
    if not include_smoke:
        out = out[~out["is_smoke"].astype(bool)]
    return out.copy()


def ok_runs(df: pd.DataFrame, include_smoke: bool = False) -> pd.DataFrame:
    """Finished runs of any kind, smoke runs excluded by default."""
    out = df[df["status"] == "ok"]
    if not include_smoke:
        out = out[~out["is_smoke"].astype(bool)]
    return out.copy()


def failed_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Runs that left a failed.json and no metrics.json."""
    return df[df["status"] == "failed"].copy()


def pick_latest(rows: pd.DataFrame) -> tuple[pd.Series | None, list[str]]:
    """Return (most recent row by mtime, run_rel of ALL matching rows).

    Callers must surface len(all) > 1 (duplicate runs for one cell) to the
    reader; this function never hides duplicates.
    """
    if rows is None or len(rows) == 0:
        return None, []
    rows = rows.sort_values("mtime")
    return rows.iloc[-1], rows["run_rel"].tolist()


def attack_cfg_key(row: pd.Series | dict) -> tuple:
    """Hashable attack-configuration key of a row (canonical ATTACK_CFG_COLS)."""
    get = row.get
    out = []
    for c in ATTACK_CFG_COLS:
        v = get(c)
        if is_missing(v):
            v = None
        elif isinstance(v, float):
            v = round(v, 7)
        out.append((c, _hashable(v)))
    return tuple(out)


def train_id_key(row: pd.Series | dict) -> tuple:
    """Hashable defended-model identity (recipe, train_seed, teacher, train_attack)."""
    out = []
    for c in TRAIN_ID_COLS:
        v = row.get(c)
        out.append((c, None if is_missing(v) else _hashable(v)))
    return tuple(out)


def run_preds(row: pd.Series | dict) -> dict[str, np.ndarray] | None:
    """preds.npz arrays of an eval row (None if absent)."""
    p = row.get("preds_path")
    return load_npz(p) if p else None


def failure_reason(df_all: pd.DataFrame, filters: dict) -> str:
    """Why a table cell is empty: 'failed' if a failed.json run matches `filters`
    (canonical columns), else 'missing'."""
    fr = failed_runs(df_all)
    if len(fr) and len(find(fr, where=filters)):
        return "failed"
    return "missing"


def flat_config(row: pd.Series | dict) -> dict:
    """Flattened (dotted) view of a run's saved `config` block ({} if absent)."""
    cfg = row.get("config")
    return flatten(cfg, skip=()) if isinstance(cfg, dict) else {}


def fmt_float(v: Any, nd: int = 3) -> str:
    """Format a number with `nd` decimals; missing → '—'."""
    if is_missing(v):
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(f):
        return "—"
    return f"{f:.{nd}f}"


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Print a summary of the results index.")
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    d = build_index(a.root)
    print(f"[results_index] root={default_root(a.root)}  runs={len(d)}")
    if len(d):
        cols = ["exp_id", "status", "kind", "is_smoke"]
        print(d.groupby(cols, dropna=False).size().to_string())
