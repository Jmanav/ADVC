"""
utils/model_io.py

Shared checkpoint contract for the Dec 2026 revision scripts.
scripts/train_defense.py (writer) and scripts/evaluate.py (reader) both go
through this module.

Formats
-------
advc_slim_v1   torch.save'd dict written by save_slim_checkpoint():
    {"format": "advc_slim_v1", "meta": {...}, "epoch": int,
     "trainable": {name: CPU tensor},  # only requires_grad params, named
                                       # relative to the timm ViT core
     "optimizer": state_dict | None, "scheduler": state_dict | None,
     "rng": {"torch", "cuda", "numpy", "python"} | None}
  Reload = load_model(meta.precision) for meta.dataset
           -> [dequantize_last_blocks(n_blocks=meta.num_trainable_blocks,
                                      include_head=meta.dequantize_include_head)]
           -> load_trainable_state_dict (param.copy_, never bnb load_state_dict)
  The base weights are NOT stored: they are re-created deterministically by
  load_model (pretrained timm weights, TinyImageNet fine-tuned base, PTQ).

legacy_state_dict   July fp32/int8 `*_epochNN.pt` (raw model state_dict).
legacy_full_model   July int4 `*_epochNN_full_model.pt` (pickled nn.Module).
  Both are loaded by run.py:load_eval_model, which already handles the INT8
  "load before the first forward" rule, head padding (pad_int8_state_dict),
  weights_only=False pickles, missing timm attributes and the fp32-bias guard.

Results root: resolve_results_root() -> env RESULTS_DIR, else
/kaggle/working/results if /kaggle/working exists, else <cwd>/results.
"""

from __future__ import annotations

import datetime as _dt
import os
import random
import tempfile
from pathlib import Path
from typing import Any

FORMAT_SLIM = "advc_slim_v1"
FMT_LEGACY_SD = "legacy_state_dict"
FMT_LEGACY_FULL = "legacy_full_model"

REPO_ROOT = Path(__file__).resolve().parent.parent

# Keys every slim checkpoint's meta must carry (save_slim_checkpoint checks).
REQUIRED_META = ("dataset", "precision", "defense", "recipe_name", "recipe",
                 "dequantize_last_blocks", "num_trainable_blocks", "train_seed",
                 "data_seed", "eps")

DATASET_ALIASES = {"tiny": "tiny-imagenet", "tiny-imagenet": "tiny-imagenet",
                   "tinyimagenet": "tiny-imagenet", "imagenette": "imagenette"}


def canonical_dataset(name: str) -> str:
    """'tiny' / 'tiny-imagenet' -> 'tiny-imagenet'; 'imagenette' -> 'imagenette'."""
    key = str(name).strip().lower()
    if key not in DATASET_ALIASES:
        raise ValueError(f"unknown dataset {name!r}; use imagenette or tiny")
    return DATASET_ALIASES[key]


def resolve_results_root() -> Path:
    """Results root: $RESULTS_DIR, else /kaggle/working/results when
    /kaggle/working exists, else ./results (relative to the cwd)."""
    env = os.environ.get("RESULTS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/results")
    return (Path.cwd() / "results").resolve()


# ── RNG state ─────────────────────────────────────────────────────────────────

def rng_state() -> dict:
    """Capture torch CPU, all CUDA, numpy and python RNG states."""
    import torch

    st: dict = {"torch": torch.get_rng_state(), "cuda": None, "numpy": None,
                "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np

        st["numpy"] = np.random.get_state()
    except ImportError:
        pass
    return st


def restore_rng_state(st: dict | None) -> None:
    """Inverse of rng_state(); missing entries are skipped."""
    if not st:
        return
    import torch

    if st.get("torch") is not None:
        torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except Exception as exc:  # different GPU count
            print(f"[model_io] could not restore CUDA RNG state: {exc!r}", flush=True)
    if st.get("numpy") is not None:
        import numpy as np

        np.random.set_state(st["numpy"])
    if st.get("python") is not None:
        random.setstate(st["python"])


# ── slim checkpoints ──────────────────────────────────────────────────────────

def _vit_core(model):
    """(prefix, core): the timm ViT inside `model` (see loader._find_vit_core);
    falls back to (\"\", model) if no `.blocks` module is found."""
    from models.loader import _find_vit_core

    try:
        return _find_vit_core(model)
    except ValueError:
        return "", model


def _git_commit() -> str | None:
    try:
        from utils.runlog import git_info

        g = git_info()
        return g.get("sha") + ("-dirty" if g.get("dirty") else "") if g.get("sha") else None
    except Exception:
        return None


def save_slim_checkpoint(
    path: str | Path,
    *,
    model,
    meta: dict,
    optimizer=None,
    scheduler=None,
    rng: bool = True,
    epoch: int,
) -> str:
    """Atomically write an advc_slim_v1 checkpoint (tmp file + os.replace).

    `trainable` holds every requires_grad parameter of the timm ViT core of
    `model` (wrappers such as _LogitsWrapper / Logits are looked through), so
    the names match a bare load_model() result. meta must contain
    REQUIRED_META; `git_commit`, `created_utc`, `format` and the trainable
    element count are added when missing.

    Args:
        path: Target file (parent dirs created).
        model: The model being trained (wrapped or not).
        meta: Provenance dict (see REQUIRED_META).
        optimizer / scheduler: Saved via .state_dict() when given.
        rng: Also store rng_state() (for exact resume).
        epoch: 1-based epoch just completed.

    Returns:
        The absolute path written.
    """
    import torch
    from models.loader import trainable_state_dict

    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"slim checkpoint meta is missing {missing}")
    _, core = _vit_core(model)
    sd = trainable_state_dict(core)
    if not sd:
        raise ValueError("model has no requires_grad parameters: nothing to save")
    meta = dict(meta)
    meta["dataset"] = canonical_dataset(meta["dataset"])
    meta.setdefault("dequantize_include_head", True)
    meta.setdefault("git_commit", _git_commit())
    meta.setdefault("created_utc", _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    meta["n_trainable_tensors"] = len(sd)
    meta["n_trainable_elements"] = int(sum(v.numel() for v in sd.values()))
    obj = {
        "format": FORMAT_SLIM,
        "meta": meta,
        "epoch": int(epoch),
        "trainable": sd,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": rng_state() if rng else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return str(path.resolve())


def read_slim_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    """torch.load a slim checkpoint (weights_only=False: it holds numpy/python
    RNG states; these files are produced by this repo only)."""
    import torch

    obj = torch.load(str(path), map_location=map_location, weights_only=False)
    if not isinstance(obj, dict) or obj.get("format") != FORMAT_SLIM:
        raise ValueError(f"{path} is not an {FORMAT_SLIM} checkpoint")
    return obj


def detect_format(path: str | Path) -> str:
    """advc_slim_v1 | legacy_full_model | legacy_state_dict.

    `*_full_model.pt` is a legacy pickle. Otherwise the file is opened with
    weights_only=True first (works for legacy state_dicts); a slim file needs
    weights_only=False and is recognised by its "format" key.
    """
    import torch

    p = Path(path)
    if p.name.endswith("_full_model.pt"):
        return FMT_LEGACY_FULL
    try:
        obj = torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception:
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and obj.get("format") == FORMAT_SLIM:
        return FORMAT_SLIM
    if isinstance(obj, dict):
        return FMT_LEGACY_SD
    if isinstance(obj, torch.nn.Module):
        return FMT_LEGACY_FULL
    raise ValueError(f"cannot determine checkpoint format of {p} (type {type(obj).__name__})")


def legacy_precision_from_name(path: str | Path) -> str | None:
    """'at_int8_epoch07.pt' -> 'int8' (July naming, defenses/*:save_checkpoint); else None."""
    import re

    m = re.search(r"(?:^|_)(fp32|int8|int4)_epoch\d+", Path(path).name)
    return m.group(1) if m else None


def legacy_defense_from_name(path: str | Path) -> str | None:
    """'atkd_int4_epoch07_full_model.pt' -> 'atkd'; 'at_fp32_epoch07.pt' -> 'at'; else None."""
    import re

    m = re.match(r"(atkd|at)_(?:fp32|int8|int4)_epoch\d+", Path(path).name)
    return m.group(1) if m else None


def _check_cfg_dataset(cfg: dict, dataset: str) -> None:
    active = cfg["dataset"]["name"]
    if canonical_dataset(active) != canonical_dataset(dataset):
        raise ValueError(f"cfg has dataset {active!r} active but the model is for {dataset!r}; "
                         "build cfg with utils.exp_config.config_for_dataset(base.yaml, dataset)")


def load_undefended_model(dataset: str, precision: str, cfg: dict, device: str = "cuda",
                          model_name: str = "deit_small"):
    """models.loader.load_model for `dataset` (must be cfg's active dataset)
    at `precision`, in eval mode. TinyImageNet gets its fine-tuned base inside
    load_model."""
    from models.loader import load_model

    _check_cfg_dataset(cfg, dataset)
    return load_model(model_name, precision, cfg, device=device).eval()


def load_defended_model(ckpt_path: str | Path, cfg: dict, device: str = "cuda", *,
                        fmt: str = "auto", precision: str | None = None,
                        model_name: str = "deit_small", strict: bool = True):
    """Load a defended model from a slim or legacy checkpoint.

    Args:
        ckpt_path: Checkpoint file.
        cfg: Resolved base config with the checkpoint's dataset active.
        device: CUDA device string.
        fmt: "auto" | "slim" | "legacy" (legacy = state_dict or full pickle,
            told apart by the *_full_model.pt suffix / content).
        precision: Required for legacy formats (they carry no meta); for slim
            it is checked against meta.precision when given.
        model_name: models.<name> in base.yaml.
        strict: Legacy state_dict strictness (run.py default True).

    Returns:
        (model in eval mode, info) with info = {"format", "path", "meta",
        "epoch", "load": {...}}.

    Raises:
        FileNotFoundError: ckpt_path does not exist.
        ValueError: format / dataset / precision mismatch.
    """
    import torch

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    if fmt not in ("auto", "slim", "legacy"):
        raise ValueError(f"fmt must be auto|slim|legacy, got {fmt!r}")
    real = detect_format(p)
    if fmt == "slim" and real != FORMAT_SLIM:
        raise ValueError(f"{p} is {real}, not {FORMAT_SLIM}")
    if fmt == "legacy" and real == FORMAT_SLIM:
        raise ValueError(f"{p} is {FORMAT_SLIM}, not a legacy checkpoint")
    info: dict = {"format": real, "path": str(p.resolve()), "meta": None, "epoch": None, "load": {}}

    if real == FORMAT_SLIM:
        from models.loader import dequantize_last_blocks, load_model, load_trainable_state_dict

        obj = read_slim_checkpoint(p)
        meta = obj["meta"]
        info.update(meta=meta, epoch=obj.get("epoch"), precision=meta["precision"],
                    dataset=meta["dataset"], defense=meta.get("defense"))
        _check_cfg_dataset(cfg, meta["dataset"])
        if precision is not None and precision != meta["precision"]:
            raise ValueError(f"{p}: meta.precision={meta['precision']!r} but {precision!r} was requested")
        model = load_model(model_name, meta["precision"], cfg, device=device)
        if meta.get("dequantize_last_blocks"):
            info["load"]["dequantize"] = dequantize_last_blocks(
                model, n_blocks=int(meta["num_trainable_blocks"]),
                include_head=bool(meta.get("dequantize_include_head", True)))
        # Freeze everything, then load exactly the saved tensors: strict=True
        # in load_trainable_state_dict then only rejects unknown/mismatched keys.
        for prm in model.parameters():
            prm.requires_grad_(False)
        sd = obj["trainable"]
        info["load"]["trainable"] = load_trainable_state_dict(model, sd, strict=True)
        n_meta = meta.get("n_trainable_elements")
        if n_meta is not None and int(n_meta) != info["load"]["trainable"]["n_elements"]:
            raise ValueError(f"{p}: loaded {info['load']['trainable']['n_elements']} elements, "
                             f"meta says {n_meta}")
        del obj, sd
        return model.eval(), info

    inferred = legacy_precision_from_name(p)
    if precision is None:
        precision = inferred
    elif inferred is not None and inferred != precision:
        raise ValueError(f"{p}: file name says {inferred!r} but precision {precision!r} was requested")
    if precision is None:
        raise ValueError(f"{p} is {real} (no meta) and its name has no _<fp32|int8|int4>_epoch: pass precision=")
    info.update(precision=precision, dataset=cfg["dataset"]["name"],
                defense=legacy_defense_from_name(p))
    # Legacy files carry no meta; their directories are dataset-scoped
    # (results/checkpoints/<dataset>/{at,atkd}), so refuse an obvious mismatch.
    for other in ("imagenette", "tiny-imagenet"):
        if other != cfg["dataset"]["name"] and (other in p.parts or other in p.resolve().parts):
            raise ValueError(f"{p} lives under a {other!r} directory but cfg has {cfg['dataset']['name']!r} active")
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from run import load_eval_model  # run.py at the repo root

    spec = {"name": p.stem, "path": str(p.resolve()),
            "format": "full_model" if real == FMT_LEGACY_FULL else "state_dict", "strict": bool(strict)}
    if str(device) not in ("cuda", "cuda:0"):
        raise ValueError("legacy checkpoints load through run.py:load_eval_model, which uses device 'cuda'")
    model, li = load_eval_model({"model": model_name}, cfg, precision, spec)
    info["load"] = li
    if not isinstance(model, torch.nn.Module):
        raise ValueError(f"{p}: loaded object is {type(model).__name__}, not nn.Module")
    return model.eval(), info
