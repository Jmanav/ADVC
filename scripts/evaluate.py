#!/usr/bin/env python
"""
scripts/evaluate.py: one evaluation cell -> <root>/<exp_id>/<run_name>/{metrics.json, preds.npz}

    python scripts/evaluate.py --dataset tiny --precision int8 --defense none \
        --attack pgd --exp-id E2
    python scripts/evaluate.py --dataset imagenette --precision fp32 --defense at \
        --ckpt $RESULTS_DIR/T1/imagenette_fp32_at/ckpt_last.pt --attack patch --exp-id E1
    python scripts/evaluate.py --dataset tiny --attack transfer --source-precision fp32 \
        --source-defense none --targets queues/targets_tiny.yaml --exp-id E7

Paper defaults (unchanged): base.yaml attacks (FGSM eps 0.03137; torchattacks PGD
eps 0.03137, alpha 0.00784, 20 steps, random start; patch 32 px, 150 steps,
lr 0.05, one random window per batch), PIL eval transform, argmax over ALL
logits (1000-way for Imagenette, labels remapped to ImageNet indices).
Imagenette additionally stores the argmax restricted to the 10 Imagenette
logits (revision.yaml eval.restrict10_also) under metrics["restrict10"].

Image set: the legacy permutation of experiments/eval_phase1.py:109-112,
    randperm(len(val), generator=Generator().manual_seed(data_seed))[:min(val_subset_size, len(val))]
"full" = all of it; an integer N = its first N (eval_phase1.py:143-147 used 500).
--smoke = its first revision.yaml smoke.n_images, PGD smoke.pgd_steps, patch smoke.patch_steps.

Seeding: before attacking batch b, torch.manual_seed(s) and torch.cuda.manual_seed_all(s)
with s = utils.seeding.per_batch_seed(attack_seed, b) (sha256-based, collision-free).

Run name (deterministic from the arguments):
    <ds>_<precision>_<defense>_<attack>[_<suffix>...]
    ds = imagenette | tiny. For transfer, <attack> = transfer_from_<src_precision>_<src_defense>
    and <precision>_<defense> are the TARGET's. Suffixes, in this order, only when
    they differ from the defaults (base.yaml / revision.yaml) and matter for the attack:
      eps<v>        eps = v/255 (fgsm, pgd, combined, transfer)        e.g. eps4, eps0p5
      a<v>          PGD alpha = v/255 (pgd, combined, transfer)        e.g. a1
      s<K>          PGD steps (explicit --steps)                       e.g. s10
      ps<K>         patch steps (explicit --patch-steps)               e.g. ps300
      fixed<R>-<C>  fixed patch window (patch, combined)               e.g. fixed96-96
      projclean     combined projected onto B_inf(x_clean, eps)
      n<N> | full   subset differs from revision.yaml eval.subsets
      ds<seed>      data seed     as<seed>  attack seed     bs<B>  eval batch size
      smoke         --smoke
    Values within 0.1 % of the default snap to the default (so --eps 8/255 is the
    paper's 0.03137, no suffix). --run-name overrides the whole name.

Exit codes: 0 done or skipped (already done), 1 error (failed.json written),
3 missing dependency (checkpoint / dataset / fine-tuned base / targets file not
found; nothing written), 5 busy (another live process holds the run's .lock).
(4 is train_defense.py's "deadline reached"; evaluate.py never returns 4.)
The last stdout line is "ADVC_STATUS: <done|skipped|failed|missing|busy>".
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Stdlib-only at import time (torch is imported in main() after CUDA_VISIBLE_DEVICES).
from utils.model_io import canonical_dataset, resolve_results_root  # noqa: E402
from utils import results_io as rio  # noqa: E402

EXIT_OK, EXIT_ERROR, EXIT_MISSING, EXIT_BUSY = 0, 1, 3, 5
ATTACKS = ("clean", "fgsm", "pgd", "patch", "combined", "transfer")
PGD_LIKE = ("pgd", "combined", "transfer")
EPS_LIKE = ("fgsm", "pgd", "combined", "transfer")
PATCH_LIKE = ("patch", "combined")
LINF_TOL = 1e-4
SNAP_RTOL = 1e-3
BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"
REVISION_CONFIG = REPO_ROOT / "configs" / "revision.yaml"


class MissingDependency(Exception):
    """A required input file/dir does not exist (exit code 3)."""


# ── argument parsing ──────────────────────────────────────────────────────────

def parse_frac(text: str | float | None, what: str) -> float | None:
    """'8/255' or '0.0313' -> float in (0, 1]. None stays None."""
    if text is None:
        return None
    s = str(text).strip()
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            v = float(num) / float(den)
        else:
            v = float(s)
    except (ValueError, ZeroDivisionError) as exc:
        raise SystemExit(f"--{what}: cannot parse {text!r} ({exc})")
    if not 0.0 < v <= 1.0:
        raise SystemExit(f"--{what} must be in (0, 1] pixel units, e.g. 8/255 or 0.0314; got {text!r} = {v}")
    return v


def build_parser() -> argparse.ArgumentParser:
    """CLI definition (see module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["imagenette", "tiny", "tiny-imagenet"])
    ap.add_argument("--precision", choices=["fp32", "int8", "int4"],
                    help="target precision (required unless --targets is given)")
    ap.add_argument("--defense", default="none", help="none | at | atkd | <free tag> (enters the run name)")
    ap.add_argument("--ckpt", default=None, help="defended checkpoint (required unless --defense none)")
    ap.add_argument("--ckpt-format", default="auto", choices=["auto", "slim", "legacy"])
    ap.add_argument("--attack", required=True, choices=list(ATTACKS))
    ap.add_argument("--eps", default=None, help="L-inf eps in pixel units: 0.0314 or 8/255 (default base.yaml)")
    ap.add_argument("--alpha", default=None, help="PGD step: 0.0078 or 2/255 (default base.yaml pgd.alpha)")
    ap.add_argument("--alpha-factor", type=float, default=None, help="PGD alpha = factor * eps")
    ap.add_argument("--steps", type=int, default=None, help="PGD steps (default base.yaml pgd.steps)")
    ap.add_argument("--patch-steps", type=int, default=None, help="patch steps (default base.yaml patch.steps)")
    ap.add_argument("--subset", default=None, help="full | N (default revision.yaml eval.subsets[dataset][attack])")
    ap.add_argument("--patch-loc", default="random", choices=["random", "fixed"])
    ap.add_argument("--patch-offset", type=int, nargs=2, metavar=("ROW", "COL"), default=None,
                    help="fixed window top-left (default revision.yaml patch.fixed_offset)")
    ap.add_argument("--combined-project-clean", action="store_true",
                    help="combined: project onto B_inf(x_clean, eps) after FGSM and PGD")
    ap.add_argument("--data-seed", type=int, default=None, help="default revision.yaml seeds.data_seed")
    ap.add_argument("--attack-seed", type=int, default=None, help="default revision.yaml seeds.attack_seed")
    ap.add_argument("--source-precision", choices=["fp32", "int8", "int4"], default=None)
    ap.add_argument("--source-defense", default=None)
    ap.add_argument("--source-ckpt", default=None)
    ap.add_argument("--source-ckpt-format", default="auto", choices=["auto", "slim", "legacy"])
    ap.add_argument("--targets", default=None,
                    help="transfer: yaml/json list of {precision, defense, ckpt[, ckpt_format]}")
    ap.add_argument("--gpu", type=int, default=None,
                    help="sets CUDA_VISIBLE_DEVICES if unset; if already set (run_queue) it is only checked")
    ap.add_argument("--out", default=None, help="results root (default utils.model_io.resolve_results_root())")
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--batch-size", type=int, default=None, help="default revision.yaml eval.batch_size")
    ap.add_argument("--num-workers", type=int, default=None, help="default base.yaml eval.num_workers (0 with cache)")
    ap.add_argument("--eval-cache", default=None, help="optional eval tensor cache (bit-exact with PIL)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute even if metrics.json exists")
    ap.add_argument("--print-run-name", action="store_true", help="print the run name(s) and exit")
    ap.add_argument("--model", default="deit_small")
    ap.add_argument("--base-config", default=str(BASE_CONFIG))
    ap.add_argument("--revision-config", default=str(REVISION_CONFIG))
    return ap


def setup_gpu(gpu: int | None) -> dict:
    """Set CUDA_VISIBLE_DEVICES before torch is imported (env var wins if set)."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    note = None
    if gpu is not None:
        if env is None or env.strip() == "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        elif env.strip() != str(gpu):
            note = (f"CUDA_VISIBLE_DEVICES={env!r} is already set (e.g. by run_queue); "
                    f"--gpu {gpu} is ignored and the visible device 0 is used")
            print(f"[evaluate] WARNING: {note}", flush=True)
    return {"gpu_arg": gpu, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "note": note}


# ── resolution of every parameter ─────────────────────────────────────────────

def _snap(v: float | None, default: float) -> float | None:
    """Return `default` if v is within SNAP_RTOL of it (paper value kept exactly)."""
    if v is None:
        return None
    return float(default) if abs(v - float(default)) <= SNAP_RTOL * abs(float(default)) else float(v)


def fmt255(v: float) -> str:
    """0.0313725 -> '8'; 0.5/255 -> '0p5' (filename-safe)."""
    x = float(v) * 255.0
    if abs(x - round(x)) < 0.01:
        return str(int(round(x)))
    return f"{x:.3g}".replace(".", "p").replace("-", "m")


def _safe_tag(s: str, what: str) -> str:
    s = str(s).strip()
    if not s or any(c in s for c in "/\\ \t:*?\"<>|"):
        raise SystemExit(f"{what} {s!r} must be non-empty and contain no path separators/spaces")
    return s


def resolve_spec(args: argparse.Namespace, cfg: dict, rev: dict) -> dict:
    """Every parameter of the run, with defaults from base.yaml / revision.yaml."""
    ds = canonical_dataset(args.dataset)
    short = "tiny" if ds == "tiny-imagenet" else "imagenette"
    attack = args.attack
    smoke = rev.get("smoke") or {}

    d_eps = float(cfg["fgsm"]["eps"]) if attack == "fgsm" else float(cfg["pgd"]["eps"])
    eps_in = parse_frac(args.eps, "eps")
    eps = _snap(eps_in, d_eps)
    eps_eff = eps if eps is not None else d_eps
    d_alpha = float(cfg["pgd"]["alpha"])
    if args.alpha is not None and args.alpha_factor is not None:
        raise SystemExit("give --alpha or --alpha-factor, not both")
    alpha = parse_frac(args.alpha, "alpha")
    if args.alpha_factor is not None:
        if args.alpha_factor <= 0:
            raise SystemExit("--alpha-factor must be > 0")
        alpha = float(args.alpha_factor) * eps_eff
    alpha = _snap(alpha, d_alpha)
    d_steps = int(cfg["pgd"]["steps"])
    steps = int(args.steps) if args.steps is not None else (int(smoke["pgd_steps"]) if args.smoke else d_steps)
    d_psteps = int(cfg["patch"]["steps"])
    psteps = (int(args.patch_steps) if args.patch_steps is not None
              else (int(smoke["patch_steps"]) if args.smoke else d_psteps))
    if steps < 1 or psteps < 1:
        raise SystemExit("--steps / --patch-steps must be >= 1")
    loc = args.patch_loc
    offset = None
    if loc == "fixed":
        offset = [int(v) for v in (args.patch_offset or rev["patch"]["fixed_offset"])]
    elif args.patch_offset is not None:
        raise SystemExit("--patch-offset needs --patch-loc fixed")
    d_projclean = bool((rev.get("combined") or {}).get("project_clean", False))
    projclean = bool(args.combined_project_clean) or d_projclean

    sub_default = (rev["eval"]["subsets"].get(ds) or {}).get(attack, "full")
    sub_raw = args.subset if args.subset is not None else sub_default
    subset = _parse_subset(sub_raw)
    d_data_seed = int(rev["seeds"]["data_seed"])
    d_attack_seed = int(rev["seeds"]["attack_seed"])
    data_seed = d_data_seed if args.data_seed is None else int(args.data_seed)
    attack_seed = d_attack_seed if args.attack_seed is None else int(args.attack_seed)
    d_bs = int(rev["eval"]["batch_size"])
    bs = d_bs if args.batch_size is None else int(args.batch_size)
    nw = args.num_workers if args.num_workers is not None else (0 if args.eval_cache else int(cfg["eval"]["num_workers"]))

    # Cross-attack argument sanity (ignored params are reported, not silently used).
    ignored = []
    if attack not in EPS_LIKE and eps_in is not None:
        ignored.append("--eps")
    if attack not in PGD_LIKE and (args.alpha is not None or args.alpha_factor is not None or args.steps is not None):
        ignored.append("--alpha/--alpha-factor/--steps")
    if attack not in PATCH_LIKE and (args.patch_steps is not None or loc != "random"):
        ignored.append("--patch-steps/--patch-loc")
    if attack != "combined" and args.combined_project_clean:
        ignored.append("--combined-project-clean")
    for flag in ignored:
        print(f"[evaluate] note: {flag} does not apply to --attack {attack}; ignored", flush=True)

    spec = {
        "dataset": ds, "ds_short": short, "attack": attack, "model": args.model,
        "eps": eps_eff if attack in EPS_LIKE else None,
        "alpha": (alpha if alpha is not None else d_alpha) if attack in PGD_LIKE else None,
        "steps": steps if attack in PGD_LIKE else None,
        "patch_steps": psteps if attack in PATCH_LIKE else None,
        "patch_loc": loc if attack in PATCH_LIKE else None,
        "patch_offset": offset if attack in PATCH_LIKE else None,
        "project_clean": projclean if attack == "combined" else None,
        "subset": subset, "subset_default": _parse_subset(sub_default),
        "data_seed": data_seed, "attack_seed": attack_seed,
        "batch_size": bs, "num_workers": int(nw), "eval_cache": args.eval_cache,
        "smoke": bool(args.smoke), "smoke_n": int(smoke.get("n_images", 32)),
        "restrict10": bool(ds == "imagenette" and (rev.get("eval") or {}).get("restrict10_also", False)),
        "ignored_args": ignored,
    }
    sfx: list[str] = []
    if attack in EPS_LIKE and eps is not None and eps != d_eps:
        sfx.append(f"eps{fmt255(eps)}")
    if attack in PGD_LIKE and alpha is not None and alpha != d_alpha:
        sfx.append(f"a{fmt255(alpha)}")
    if attack in PGD_LIKE and args.steps is not None and int(args.steps) != d_steps:
        sfx.append(f"s{int(args.steps)}")
    if attack in PATCH_LIKE and args.patch_steps is not None and int(args.patch_steps) != d_psteps:
        sfx.append(f"ps{int(args.patch_steps)}")
    if attack in PATCH_LIKE and loc == "fixed":
        sfx.append(f"fixed{offset[0]}-{offset[1]}")
    if attack == "combined" and projclean != d_projclean:
        sfx.append("projclean" if projclean else "noprojclean")
    if not args.smoke and subset != spec["subset_default"]:
        sfx.append("full" if subset == "full" else f"n{subset}")
    if data_seed != d_data_seed:
        sfx.append(f"ds{data_seed}")
    if attack_seed != d_attack_seed:
        sfx.append(f"as{attack_seed}")
    if bs != d_bs:
        sfx.append(f"bs{bs}")
    if args.smoke:
        sfx.append("smoke")
    spec["suffix"] = sfx
    return spec


def _parse_subset(v: Any) -> str | int:
    if isinstance(v, int):
        n = v
    else:
        s = str(v).strip().lower()
        if s == "full":
            return "full"
        try:
            n = int(s)
        except ValueError:
            raise SystemExit(f"--subset must be 'full' or a positive integer, got {v!r}")
    if n <= 0:
        raise SystemExit(f"--subset must be positive, got {n}")
    return n


def run_name_for(spec: dict, precision: str, defense: str, attack_part: str | None = None) -> str:
    """<ds>_<precision>_<defense>_<attack>[_suffixes] (see module docstring)."""
    parts = [spec["ds_short"], precision, _safe_tag(defense, "--defense"), attack_part or spec["attack"]]
    return "_".join(parts + list(spec["suffix"]))


# ── targets / models ──────────────────────────────────────────────────────────

def _target(precision: str | None, defense: str | None, ckpt: str | None, fmt: str, role: str) -> dict:
    if precision not in ("fp32", "int8", "int4"):
        raise SystemExit(f"{role}: precision must be fp32|int8|int4, got {precision!r}")
    defense = _safe_tag(defense or "none", f"{role} defense")
    if defense == "none" and ckpt:
        raise SystemExit(f"{role}: a checkpoint was given with defense 'none'; give a defense tag")
    if defense != "none" and not ckpt:
        raise SystemExit(f"{role}: defense {defense!r} needs a checkpoint path")
    if fmt not in ("auto", "slim", "legacy"):
        raise SystemExit(f"{role}: ckpt_format must be auto|slim|legacy, got {fmt!r}")
    return {"precision": precision, "defense": defense,
            "ckpt": os.path.expandvars(os.path.expanduser(ckpt)) if ckpt else None, "ckpt_format": fmt}


def read_targets(path: str) -> list[dict]:
    """--targets file: yaml/json list (or {"targets": [...]}) of target dicts."""
    import yaml

    p = Path(os.path.expandvars(path))
    if not p.is_file():
        raise MissingDependency(f"--targets file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("targets")
    if not isinstance(data, list) or not data:
        raise SystemExit(f"{p}: expected a non-empty list of {{precision, defense, ckpt}}")
    return [_target(t.get("precision"), t.get("defense", "none"), t.get("ckpt"),
                    t.get("ckpt_format", "auto"), f"{p}[{i}]") for i, t in enumerate(data)]


def check_files(cfg: dict, spec: dict, models: list[dict]) -> None:
    """Raise MissingDependency for absent checkpoints, data dir, cache, TI base."""
    for m in models:
        if m["ckpt"] and not Path(m["ckpt"]).is_file():
            raise MissingDependency(f"checkpoint not found: {m['ckpt']}")
    if spec["eval_cache"]:
        if not Path(spec["eval_cache"]).is_file():
            raise MissingDependency(f"eval cache not found: {spec['eval_cache']}")
    else:
        from models.loader import resolve_data_path

        vd = resolve_data_path(REPO_ROOT, cfg["dataset"]["val_dir"])
        if not vd.is_dir():
            raise MissingDependency(f"val_dir not found: {vd} (run scripts/kaggle_setup.py)")
    if cfg["dataset"].get("finetuned_base"):
        from models.loader import _resolve_finetuned_path

        try:
            _resolve_finetuned_path(cfg)
        except FileNotFoundError as exc:
            raise MissingDependency(str(exc))


def load_one(m: dict, cfg: dict, spec: dict) -> tuple[Any, dict]:
    """Load one model (undefended or defended), wrapped in eval_core.Logits.

    Returns (wrapped model, info) with info = {precision, defense, checkpoint, counts}.
    """
    from models.loader import count_params
    from utils.eval_core import wrap_logits
    from utils.model_io import load_defended_model, load_undefended_model

    t0 = time.perf_counter()
    if m["defense"] == "none":
        model = load_undefended_model(spec["dataset"], m["precision"], cfg, "cuda", model_name=spec["model"])
        ck = {"path": None, "format": "none", "meta": None}
    else:
        model, linfo = load_defended_model(m["ckpt"], cfg, "cuda", fmt=m["ckpt_format"],
                                           precision=m["precision"], model_name=spec["model"])
        ck = {"path": linfo["path"], "format": linfo["format"], "meta": linfo["meta"],
              "epoch": linfo["epoch"], "load": linfo["load"]}
        ck.update({f"file_{k}": v for k, v in rio.file_sha256(m["ckpt"]).items()})
        meta_def = (linfo["meta"] or {}).get("defense") or linfo.get("defense")  # slim meta / legacy file name
        if meta_def is not None and str(meta_def) != m["defense"]:
            print(f"[evaluate] note: --defense tag {m['defense']!r} vs checkpoint meta.defense {meta_def!r}",
                  flush=True)
    try:
        counts = count_params(model)
    except Exception as exc:  # accounting must not kill an eval
        counts = {"error": f"{type(exc).__name__}: {exc}"}
    info = {"precision": m["precision"], "defense": m["defense"], "checkpoint": ck, "counts": counts,
            "load_seconds": round(time.perf_counter() - t0, 3)}
    return wrap_logits(model), info


def ckpt_matches(prev: dict | None, m: dict) -> bool:
    """Does a finished run's metrics.json refer to the same checkpoint file?"""
    if prev is None:
        return True
    pc = prev.get("checkpoint") or {}
    if not m["ckpt"]:
        return pc.get("path") is None
    if not Path(m["ckpt"]).is_file():
        # A done run whose checkpoint was not restored this session: nothing to
        # compare against, and nothing needs it, so trust the finished run.
        print(f"[evaluate] note: {m['ckpt']} is absent; cannot re-verify the done run's checkpoint",
              flush=True)
        return pc.get("path") is not None
    cur = rio.file_sha256(m["ckpt"])
    if pc.get("file_sha256"):
        return pc["file_sha256"] == cur["sha256"] and pc.get("file_size") == cur["size"]
    return pc.get("path") == str(Path(m["ckpt"]).resolve())


# ── data ──────────────────────────────────────────────────────────────────────

def build_data(cfg: dict, spec: dict):
    """(dataset, ordered indices, labels, subset info). Index rule: see docstring."""
    import torch

    if spec["eval_cache"]:
        from utils.tensor_cache import load_eval_cache

        ds = load_eval_cache(spec["eval_cache"], cfg)
        source = {"kind": "tensor_cache", "path": str(spec["eval_cache"])}
    else:
        from utils.datasets import build_eval_transform, build_remapped_folder

        ds = build_remapped_folder(cfg["dataset"]["val_dir"], build_eval_transform(cfg), cfg)
        source = {"kind": "image_folder", "root": str(cfg["dataset"]["val_dir"])}
    targets = getattr(ds, "targets", None)
    if targets is None:
        targets = [y for _, y in ds.samples]
    targets = [int(t) for t in targets]
    n_all = len(targets)
    # experiments/eval_phase1.py:109-112 (build_val_loader) and :143-147 (patch prefix).
    rng = torch.Generator()
    rng.manual_seed(int(spec["data_seed"]))
    n_full = min(int(cfg["dataset"]["val_subset_size"]), n_all)
    perm = torch.randperm(n_all, generator=rng)[:n_full].tolist()
    if spec["smoke"]:
        kind, idx = "smoke_prefix", perm[: spec["smoke_n"]]
    elif spec["subset"] == "full":
        kind, idx = "full", perm
    else:
        k = int(spec["subset"])
        if k > n_full:
            raise SystemExit(f"--subset {k} exceeds the permutation length {n_full}")
        kind, idx = "prefix", perm[:k]
    labels = [targets[i] for i in idx]
    sha = hashlib.sha256(json.dumps({"dataset": spec["dataset"], "indices": idx, "labels": labels},
                                    separators=(",", ":")).encode()).hexdigest()
    print(f"[evaluate] val subset: {len(idx)} of {n_full} (dataset {n_all}), data_seed={spec['data_seed']}, "
          f"first 5 indices={perm[:5]}", flush=True)
    info = {"kind": kind, "n": len(idx), "n_permutation": n_full, "n_dataset": n_all,
            "data_seed": spec["data_seed"], "sha256_indices_labels": sha,
            "sha256_indices": hashlib.sha256(json.dumps(idx).encode()).hexdigest(),
            "permutation_first5": perm[:5], "rule": "randperm(len(val), Generator().manual_seed(data_seed))"
            "[:min(val_subset_size, len(val))][:N]  (experiments/eval_phase1.py:109-112, 143-147)",
            "source": source}
    return ds, idx, labels, info


# ── attacks ───────────────────────────────────────────────────────────────────

def attack_cfg(cfg: dict, spec: dict) -> dict:
    """Deep copy of cfg with the run's eps/alpha/steps/patch overrides."""
    c = copy.deepcopy(cfg)
    if spec["eps"] is not None:
        if spec["attack"] == "fgsm":
            c["fgsm"]["eps"] = spec["eps"]
        else:  # pgd / combined / transfer: FGSM (combined) and PGD share eps
            c["fgsm"]["eps"] = spec["eps"]
            c["pgd"]["eps"] = spec["eps"]
    if spec["alpha"] is not None:
        c["pgd"]["alpha"] = spec["alpha"]
    if spec["steps"] is not None:
        c["pgd"]["steps"] = spec["steps"]
    if spec["patch_steps"] is not None:
        c["patch"]["steps"] = spec["patch_steps"]
    return c


def build_attack(model, acfg: dict, spec: dict):
    """The attack callable (images, labels) -> adv for spec['attack'] (None for clean)."""
    a = spec["attack"]
    if a == "clean":
        return None
    if a == "fgsm":
        import attacks.fgsm as m

        return m.build_attack(model, acfg)
    if a in ("pgd", "transfer"):
        import attacks.pgd as m  # torchattacks.PGD, exactly the paper's attack

        return m.build_attack(model, acfg)
    off = tuple(spec["patch_offset"]) if spec["patch_offset"] else None
    if a == "patch":
        import attacks.patch as m

        return m.build_attack(model, acfg, location=spec["patch_loc"], offset=off)
    if a == "combined":
        import attacks.combined as m

        return m.build_attack(model, acfg, project_clean=bool(spec["project_clean"]),
                              patch_location=spec["patch_loc"], patch_offset=off,
                              eps=float(acfg["pgd"]["eps"]))
    raise ValueError(a)


def attack_params(acfg: dict, spec: dict) -> dict:
    """Parameters actually used (for metrics.json)."""
    a = spec["attack"]
    if a == "clean":
        return {"name": "clean"}
    fg = {"eps": float(acfg["fgsm"]["eps"]), "lib": "torchattacks.FGSM"}
    pg = {"eps": float(acfg["pgd"]["eps"]), "alpha": float(acfg["pgd"]["alpha"]),
          "steps": int(acfg["pgd"]["steps"]), "random_start": True, "lib": "torchattacks.PGD"}
    pa = {"patch_size": int(acfg["patch"]["patch_size"]), "steps": int(acfg["patch"]["steps"]),
          "lr": float(acfg["patch"]["lr"]), "location": spec["patch_loc"], "offset": spec["patch_offset"],
          "universal_per_batch": True, "batch_size": spec["batch_size"], "lib": "attacks.patch.PatchAttack"}
    if a == "fgsm":
        return {"name": "fgsm", **fg}
    if a in ("pgd", "transfer"):
        return {"name": a, **pg}
    if a == "patch":
        return {"name": "patch", **pa}
    return {"name": "combined", "order": ["fgsm", "pgd", "patch"], "fgsm": fg, "pgd": pg, "patch": pa,
            "project_clean": bool(spec["project_clean"]),
            "linf_bound_outside_patch": (float(acfg["pgd"]["eps"]) if spec["project_clean"]
                                         else float(acfg["fgsm"]["eps"]) + float(acfg["pgd"]["eps"]))}


# ── evaluation loop ───────────────────────────────────────────────────────────

class Acc:
    """Per-model accumulators of per-image predictions."""

    def __init__(self, restrict10: bool) -> None:
        self.restrict10 = restrict10
        self.clean: list = []
        self.adv: list = []
        self.clean10: list = []
        self.adv10: list = []

    def add(self, logits, which: str, idx10) -> None:
        import numpy as np
        from utils.metrics_v2 import restrict_argmax

        z = logits.detach().float().cpu().numpy()
        getattr(self, which).append(np.argmax(z, axis=1).astype(np.int64))
        if self.restrict10:
            getattr(self, which + "10").append(restrict_argmax(z, idx10).astype(np.int64))

    @staticmethod
    def cat(parts: list):
        import numpy as np

        return np.concatenate(parts) if parts else None


def run_loop(eval_models: list[tuple[str, Any]], attacker, loader, spec: dict, cfg: dict,
             locks: list, n_total: int) -> dict:
    """Evaluate every model in `eval_models` (name, wrapped model) on the loader.
    `attacker` generates the adversarial batch (None for clean); for transfer
    it is bound to the source model, otherwise to the single evaluated model."""
    import numpy as np
    import torch
    from utils.metrics_v2 import imagenette_imagenet_indices
    from utils.seeding import per_batch_seed

    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        def tqdm(it, **_k):  # type: ignore[no-redef]
            return it

    idx10 = imagenette_imagenet_indices() if spec["restrict10"] else None
    accs = {name: Acc(spec["restrict10"]) for name, _ in eval_models}
    std = torch.tensor(cfg["dataset"]["std"], dtype=torch.float32).view(1, -1, 1, 1).cuda()
    linf, linf_out, prow, pcol, labels_all = [], [], [], [], []
    ps = int(cfg["patch"]["patch_size"])
    t_attack = t_fwd = 0.0
    nb = len(loader)
    for b, (x, y) in enumerate(tqdm(loader, desc=f"{spec['attack']}", leave=False)):
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        labels_all.append(y.cpu().numpy().astype(np.int64))
        t0 = time.perf_counter()
        with torch.no_grad():
            for name, m in eval_models:
                accs[name].add(m(x), "clean", idx10)
        torch.cuda.synchronize()
        t_fwd += time.perf_counter() - t0
        if attacker is not None:
            s = per_batch_seed(spec["attack_seed"], b)
            torch.manual_seed(s)
            torch.cuda.manual_seed_all(s)
            t0 = time.perf_counter()
            adv = attacker(x, y)
            torch.cuda.synchronize()
            t_attack += time.perf_counter() - t0
            t0 = time.perf_counter()
            with torch.no_grad():
                for name, m in eval_models:
                    accs[name].add(m(adv), "adv", idx10)
                d = ((adv.detach().float() - x.float()) * std).abs()
                linf.append(d.flatten(1).amax(1).cpu().numpy().astype(np.float32))
                loc = getattr(attacker, "last_location", None) if spec["attack"] in PATCH_LIKE else None
                if loc is not None:
                    r, c = int(loc[0]), int(loc[1])
                    d[:, :, r:r + ps, c:c + ps] = 0.0
                    linf_out.append(d.flatten(1).amax(1).cpu().numpy().astype(np.float32))
                    prow.append(np.full(x.shape[0], r, dtype=np.int16))
                    pcol.append(np.full(x.shape[0], c, dtype=np.int16))
            torch.cuda.synchronize()
            t_fwd += time.perf_counter() - t0
            del adv, d
        for lk in locks:
            lk.heartbeat(progress={"batch": b + 1, "of": nb, "images": n_total})
    out = {"labels": Acc.cat(labels_all), "accs": accs, "linf": Acc.cat(linf),
           "linf_outside_patch": Acc.cat(linf_out), "patch_row": Acc.cat(prow), "patch_col": Acc.cat(pcol),
           "seconds_attack": round(t_attack, 3), "seconds_forward": round(t_fwd, 3)}
    return out


def metrics_block(labels, clean, adv) -> dict:
    """compute_metrics + Wilson 95% CIs for clean and robust accuracy."""
    from utils.metrics_v2 import compute_metrics
    from utils.runlog import wilson_interval

    m = compute_metrics(labels, clean, adv)
    m["clean_ci95_wilson"] = list(wilson_interval(m["n_clean_correct"], m["n"]))
    if adv is not None:
        m["robust_ci95_wilson"] = list(wilson_interval(m["n_robust_correct"], m["n"]))
    else:
        m.update({"robust_acc": None, "asr_all": None, "asr_on_correct": None, "gap": None,
                  "n_initially_correct": m["n_clean_correct"], "robust_ci95_wilson": None})
    return m


def linf_summary(loop: dict, spec: dict, acfg: dict) -> dict:
    """max per-image L-inf (pixel space) and the violation count for the attack's bound."""
    a = spec["attack"]
    if loop["linf"] is None:
        return {"max_linf_pixel": None, "linf_bound": None, "linf_violation_count": None}
    out = {"max_linf_pixel": float(loop["linf"].max()) if loop["linf"].size else None}
    bound = None
    arr = loop["linf"]
    if a == "fgsm":
        bound = float(acfg["fgsm"]["eps"])
    elif a in ("pgd", "transfer"):
        bound = float(acfg["pgd"]["eps"])
    elif a == "patch":
        bound, arr = 0.0, loop["linf_outside_patch"]
    elif a == "combined":
        bound = (float(acfg["pgd"]["eps"]) if spec["project_clean"]
                 else float(acfg["fgsm"]["eps"]) + float(acfg["pgd"]["eps"]))
        arr = loop["linf_outside_patch"]
    if arr is not None and bound is not None:
        viol = int((arr > bound + LINF_TOL).sum())
        out.update(linf_bound=bound, linf_bound_applies_to=("outside the patch window" if a in PATCH_LIKE
                                                              else "whole image"),
                   linf_violation_count=viol,
                   max_linf_outside_patch=(float(loop["linf_outside_patch"].max())
                                           if loop["linf_outside_patch"] is not None else None))
        if viol:
            out["linf_warning"] = f"{viol} images exceed the L-inf bound {bound:.6f} (+{LINF_TOL})"
            print(f"[evaluate] WARNING: {out['linf_warning']}", flush=True)
    return out


# ── main ──────────────────────────────────────────────────────────────────────

def _status(s: str, code: int) -> int:
    print(f"ADVC_STATUS: {s}", flush=True)
    return code


def _sha_file(p: str | Path) -> str | None:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    """Parse, resolve, load, evaluate, write. Returns the exit code."""
    args = build_parser().parse_args(argv)
    gpu_info = setup_gpu(args.gpu)
    t_start = time.time()
    start_utc = rio.utc_now()

    import yaml

    rev = yaml.safe_load(Path(args.revision_config).read_text(encoding="utf-8"))
    from utils.exp_config import config_for_dataset  # imports torch via models.loader

    ds = canonical_dataset(args.dataset)
    cfg = config_for_dataset(args.base_config, ds)
    if cfg["dataset"]["name"] != ds:
        raise SystemExit(f"dataset activation failed: {cfg['dataset']['name']} != {ds}")
    spec = resolve_spec(args, cfg, rev)
    exp_id = _safe_tag(args.exp_id, "--exp-id")
    root = Path(args.out).expanduser().resolve() if args.out else resolve_results_root()

    # Models: target(s) and, for transfer, the source.
    if spec["attack"] == "transfer":
        if not args.source_precision:
            raise SystemExit("--attack transfer needs --source-precision (and --source-defense/--source-ckpt)")
        source = _target(args.source_precision, args.source_defense or "none", args.source_ckpt,
                         args.source_ckpt_format, "source")
        try:
            targets = (read_targets(args.targets) if args.targets
                       else [_target(args.precision, args.defense, args.ckpt, args.ckpt_format, "target")])
        except MissingDependency as exc:
            print(f"[evaluate] MISSING: {exc}", flush=True)
            return _status("missing", EXIT_MISSING)
        apart = f"transfer_from_{source['precision']}_{source['defense']}"
        if args.run_name and len(targets) > 1:
            raise SystemExit("--run-name cannot be used with several --targets")
        for t in targets:
            t["run_name"] = args.run_name or run_name_for(spec, t["precision"], t["defense"], apart)
        source["run_name"] = run_name_for(spec, source["precision"], source["defense"], apart)
        # The source run dir holds its white-box PGD results; dedupe if it is also a target.
        evals = {t["run_name"]: t for t in targets}
        evals.setdefault(source["run_name"], dict(source))
    else:
        if args.targets or args.source_precision:
            raise SystemExit("--targets / --source-* only apply to --attack transfer")
        if not args.precision:
            raise SystemExit("--precision is required")
        t = _target(args.precision, args.defense, args.ckpt, args.ckpt_format, "target")
        t["run_name"] = args.run_name or run_name_for(spec, t["precision"], t["defense"])
        source = None
        evals = {t["run_name"]: t}

    for name in evals:
        rio.run_dir(root, exp_id, _safe_tag(name, "run name"))  # validates names
    if args.print_run_name:
        for name in evals:
            print(name)
        return EXIT_OK

    # Skip what is done (refusing a done run that points at a different checkpoint).
    # Done first, so a finished queue line exits 0 even when this session has not
    # restored its data / checkpoints (check_files below only guards real work).
    todo: dict = {}
    for name, m in evals.items():
        rd = rio.run_dir(root, exp_id, name)
        if rio.is_done(rd) and not args.force:
            if not ckpt_matches(rio.read_metrics(rd), m):
                print(f"[evaluate] ERROR: {rd} is done but was computed from a different checkpoint than "
                      f"{m['ckpt']}; use a different --defense tag / --run-name, or --force", flush=True)
                return _status("failed", EXIT_ERROR)
            print(f"[evaluate] skip (done): {rd}", flush=True)
            continue
        todo[name] = m
    if not todo:
        return _status("skipped", EXIT_OK)

    try:
        check_files(cfg, spec, list(todo.values()) + ([source] if source else []))
    except MissingDependency as exc:
        print(f"[evaluate] MISSING: {exc}", flush=True)
        return _status("missing", EXIT_MISSING)

    import torch

    if not torch.cuda.is_available():
        print("[evaluate] CUDA is not available; this script never runs on CPU (CLAUDE.md).", flush=True)
        return _status("failed", EXIT_ERROR)

    locks: list = []
    rds = {name: rio.run_dir(root, exp_id, name, create=True) for name in todo}
    try:
        for name, rd in rds.items():
            locks.append(rio.RunLock(rd, info={"argv": sys.argv, "exp_id": exp_id, "run_name": name}).acquire())
    except rio.LockBusy as exc:
        for lk in locks:
            lk.release()
        print(f"[evaluate] BUSY: {exc}", flush=True)
        return _status("busy", EXIT_BUSY)
    if not args.force:  # another process may have finished a run between the check and the lock
        for (name, rd), lk in list(zip(list(rds.items()), list(locks))):
            if rio.is_done(rd):
                print(f"[evaluate] skip (finished meanwhile): {rd}", flush=True)
                lk.release()
                locks.remove(lk)
                del rds[name], todo[name]
        if not todo:
            return _status("skipped", EXIT_OK)

    try:
        if args.force:
            for rd in rds.values():
                for fn in (rio.METRICS_FILE, rio.PREDS_FILE):
                    p = rd / fn
                    if p.is_file():
                        stem, _, ext = fn.partition(".")
                        os.replace(str(p), str(rd / f"{stem}_prev_{rio.utc_stamp()}.{ext}"))
        written = _evaluate(args, spec, cfg, rev, root, exp_id, source, todo, rds, locks,
                            gpu_info, t_start, start_utc)
    except BaseException as exc:  # noqa: BLE001 — record every failure, then exit 1
        tb = traceback.format_exc()
        print(tb, flush=True)
        for name, rd in rds.items():
            if not rio.is_done(rd):
                rio.write_failed(rd, exc, tb, extra={"argv": sys.argv, "run_name": name})
        for lk in locks:
            lk.release()
        if isinstance(exc, KeyboardInterrupt):
            raise
        return _status("failed", EXIT_ERROR)
    for lk in locks:
        lk.release()
    for p in written:
        print(f"[evaluate] wrote {p}", flush=True)
    return _status("done", EXIT_OK)


def _evaluate(args, spec, cfg, rev, root, exp_id, source, todo, rds, locks, gpu_info, t_start, start_utc) -> list:
    """Load models, run the loop, write one run dir per evaluated model."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from utils.runlog import config_sha256
    from utils.seeding import set_eval_determinism

    det = set_eval_determinism(False)
    ds, idx, labels, subset_info = build_data(cfg, spec)
    loader = DataLoader(Subset(ds, idx), batch_size=spec["batch_size"], shuffle=False,
                        num_workers=spec["num_workers"], pin_memory=True)
    acfg = attack_cfg(cfg, spec)

    t_load = time.perf_counter()
    loaded: dict = {}
    infos: dict = {}
    for name, m in todo.items():
        loaded[name], infos[name] = load_one(m, cfg, spec)
    src_model = src_info = None
    if source is not None:
        hit = next((n for n, m in todo.items() if m["precision"] == source["precision"]
                    and m["defense"] == source["defense"] and m["ckpt"] == source["ckpt"]), None)
        if hit is not None:
            src_model, src_info = loaded[hit], infos[hit]
        else:
            src_model, src_info = load_one(source, cfg, spec)
    load_seconds = round(time.perf_counter() - t_load, 3)

    attacker = build_attack(src_model if source is not None else loaded[next(iter(loaded))], acfg, spec)
    if source is None and len(loaded) != 1:
        raise RuntimeError("non-transfer runs evaluate exactly one model")
    t_loop = time.perf_counter()
    loop = run_loop(list(loaded.items()), attacker, loader, spec, cfg, locks, len(idx))
    loop_seconds = round(time.perf_counter() - t_loop, 3)
    if loop["labels"] is None or len(loop["labels"]) != len(idx) or list(loop["labels"]) != list(labels):
        raise RuntimeError("loader labels do not match the subset labels (order changed?)")

    base_blocks = {k: cfg.get(k) for k in ("seed", "dataset", "models", "compression", "fgsm", "pgd",
                                            "patch", "eval")}
    attack_blocks = {k: acfg.get(k) for k in ("fgsm", "pgd", "patch")}
    config = {"base": base_blocks, "attack_overrides_applied": attack_blocks, "revision": rev,
              "base_yaml_sha256": _sha_file(args.base_config),
              "revision_yaml_sha256": _sha_file(args.revision_config)}
    config["resolved_sha256"] = config_sha256({"base": base_blocks, "attack": attack_blocks, "revision": rev})
    env = rio.env_info()
    env["gpu_setup"] = gpu_info
    env["determinism"] = det
    lsum = linf_summary(loop, spec, acfg)
    params = attack_params(acfg, spec)
    import numpy as np

    written = []
    for name, m in todo.items():
        acc = loop["accs"][name]
        clean, adv = Acc.cat(acc.clean), Acc.cat(acc.adv)
        mt = metrics_block(loop["labels"], clean, adv)
        rec = {
            "schema": "advc_eval_v1", "exp_id": exp_id, "run_name": name,
            "status": "done", "dataset": spec["dataset"], "precision": m["precision"], "defense": m["defense"],
            "attack": spec["attack"], "prediction_rule": "argmax over all logits",
            "args": vars(args), "spec": spec, "config": config, "env_info": env, "git": env.get("git"),
            "start_time": start_utc, "end_time": rio.utc_now(), "wall_seconds": round(time.time() - t_start, 3),
            "load_seconds_total": load_seconds, "loop_seconds": loop_seconds,
            "seconds_attack": loop["seconds_attack"], "seconds_forward": loop["seconds_forward"],
            "n_images": mt["n"],
            "clean_acc": mt["clean_acc"], "robust_acc": mt["robust_acc"], "asr_all": mt["asr_all"],
            "asr_on_correct": mt["asr_on_correct"], "n_initially_correct": mt["n_initially_correct"],
            "gap": mt["gap"], "clean_ci95_wilson": mt["clean_ci95_wilson"],
            "robust_ci95_wilson": mt["robust_ci95_wilson"], "metrics": mt,
            **lsum, "attack_params": params, "subset": subset_info,
            "checkpoint": infos[name]["checkpoint"], "model_counts": infos[name]["counts"],
            "model_load_seconds": infos[name]["load_seconds"],
        }
        if spec["restrict10"]:
            rec["restrict10"] = {"rule": "argmax over the 10 Imagenette ImageNet logits "
                                         "(utils.metrics_v2.restrict_argmax)",
                                 **metrics_block(loop["labels"], Acc.cat(acc.clean10), Acc.cat(acc.adv10))}
        if source is not None:
            rec["transfer"] = {"source": {k: source[k] for k in ("precision", "defense", "ckpt", "ckpt_format")},
                               "source_run_name": source["run_name"],
                               "source_checkpoint": src_info["checkpoint"],
                               "white_box": name == source["run_name"]}
        arrays = {"indices": np.asarray(idx, dtype=np.int64), "labels": loop["labels"],
                  "clean_pred": clean, "adv_pred": adv}
        if spec["restrict10"]:
            arrays.update(clean_pred10=Acc.cat(acc.clean10), adv_pred10=Acc.cat(acc.adv10))
        if loop["linf"] is not None:
            arrays["linf"] = loop["linf"]
        for k in ("linf_outside_patch", "patch_row", "patch_col"):
            if loop[k] is not None:
                arrays[k] = loop[k]
        rd = rds[name]
        rio.write_preds(rd, **arrays)
        rio.write_metrics(rd, rec)  # last: marks the run done
        written.append(rd)
        msg = f"[evaluate] {name}: clean={mt['clean_acc']:.4f}"
        if mt["robust_acc"] is not None:
            msg += f" robust={mt['robust_acc']:.4f} asr_on_correct={mt['asr_on_correct']}"
        print(msg + f" n={mt['n']}", flush=True)
    del loaded, src_model
    torch.cuda.empty_cache()
    return written


if __name__ == "__main__":
    sys.exit(main())
