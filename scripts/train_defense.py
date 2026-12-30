#!/usr/bin/env python
"""
scripts/train_defense.py

Train one defended DeiT-S (AT or AT+KD) for the Dec 2026 revision. One process =
one run = one GPU (never DataParallel/DDP with bitsandbytes). The training loop
is defenses/train_v2.py; this file resolves the CLI, the recipe, the run name
and the run directory, holds the run lock and maps outcomes to exit codes.

Recipes (configs/revision.yaml `recipes`):
  paper            Section 1 as written (default): last 4 blocks + head dequantised
                   to FP32 and trained (7,482,856 / 7,174,856 params at every
                   precision), FGSM-RS step eps with projection, 50 % clean
                   mixing, split CE, per-step linear warmup, 500-image held-out
                   train slice evaluated every epoch (clean / FGSM / PGD-10).
  july_imagenette  what produced the June Imagenette Phase-2 rows (bac7982):
                   plain FGSM, 100 % adversarial, CE over the batch, lr/10 epoch 1,
                   legacy freeze (~21k params at INT8/INT4), full train split.
  july_tiny        the July TinyImageNet rows (f599193): FGSM-RS step eps WITHOUT
                   projection (up to 2 eps), 50 % mixing, CE over the batch, lr/10,
                   legacy freeze, full train split.
  july_* also reproduce the July global-RNG consumption order (data order,
  augmentation, random starts): see defenses/train_v2.py LEGACY_RNG_RECIPES.

Epochs, optimizer (AdamW), LR per precision, weight decay, warmup length, batch
size, eps, KD alpha / tau come ONLY from configs/base.yaml (defense.*, at_kd.*).
--smoke: revision.yaml smoke.epochs (1) epoch on smoke.train_images training
images, smoke.holdout held-out images, PGD-smoke.pgd_steps held-out eval.

Output: <root>/<exp_id>/<run_name>/ with epochs.jsonl (epoch 0 = pre-training
baseline), ckpt_last.pt (advc_slim_v1, with optimizer / scheduler / RNG state),
ckpt_epoch<E>.pt (final epoch; --keep-all-epochs keeps every epoch) and, last,
metrics.json (its presence = done).

Exit codes: 0 done (or already done), 1 error (failed.json + traceback written
when the run itself failed), 3 missing dependency (teacher checkpoint, data
directory, fine-tuned base, GPU), 4 deadline reached (env ADVC_DEADLINE_UNIX;
resumable: re-run the same command).

Examples (Kaggle, one T4 each):
  python scripts/train_defense.py --dataset tiny --precision int8 --defense at --exp-id R0
  python scripts/train_defense.py --dataset imagenette --precision fp32 --defense atkd \\
      --exp-id T2 --teacher /kaggle/working/results/R0/imagenette_fp32_at_paper_s42/ckpt_last.pt
  python scripts/train_defense.py --dataset tiny --precision int4 --defense at --exp-id SMOKE --smoke
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

BASE_YAML = _ROOT / "configs" / "base.yaml"
REVISION_YAML = _ROOT / "configs" / "revision.yaml"
EXIT_OK, EXIT_ERROR, EXIT_MISSING, EXIT_DEADLINE, EXIT_BUSY = 0, 1, 3, 4, 5


def _frac(text: str) -> float:
    """argparse type: float or "a/b" fraction (e.g. 8/255)."""
    s = str(text).strip()
    if "/" in s:
        a, b = s.split("/", 1)
        return float(a) / float(b)
    return float(s)


def build_parser() -> argparse.ArgumentParser:
    """CLI definition (no torch import here, so --gpu can set CUDA_VISIBLE_DEVICES first)."""
    p = argparse.ArgumentParser(description="Train one defended DeiT-S (AT / AT+KD), revision 2026-12.")
    p.add_argument("--dataset", required=True, choices=["imagenette", "tiny"])
    p.add_argument("--precision", required=True, choices=["fp32", "int8", "int4"])
    p.add_argument("--defense", required=True, choices=["at", "atkd"])
    p.add_argument("--recipe", default="paper", choices=["paper", "july_imagenette", "july_tiny"])
    g = p.add_argument_group("recipe overrides (each recorded in meta and the run name)")
    g.add_argument("--train-attack", choices=["fgsm", "fgsm_rs", "pgd"])
    g.add_argument("--pgd-steps", type=int, help="PGD-AT steps K (default revision.yaml pgd_at.steps)")
    g.add_argument("--pgd-alpha", type=_frac, help="PGD-AT step (default pgd_at.alpha_factor * eps)")
    g.add_argument("--clean-mix", type=float, help="fraction of each batch left clean, in [0, 1)")
    g.add_argument("--random-start", action=argparse.BooleanOptionalAction, default=None)
    g.add_argument("--step-factor", type=float, help="FGSM step = step_factor * eps")
    g.add_argument("--project", action=argparse.BooleanOptionalAction, default=None)
    g.add_argument("--kd-direction", choices=["t_s", "s_t"], help="atkd only")
    g.add_argument("--dequantize", action=argparse.BooleanOptionalAction, default=None,
                   help="dequantise + train the last N blocks and head")
    g.add_argument("--eps", type=_frac, help="L-inf eps (float or 8/255); default base.yaml defense.at_eps")
    p.add_argument("--teacher", default="fp32_clean",
                   help="atkd only: fp32_clean (load_model fp32 for the dataset) or a checkpoint PATH")
    p.add_argument("--train-seed", type=int)
    p.add_argument("--data-seed", type=int, help="ONLY picks the held-out slice (default revision.yaml)")
    p.add_argument("--holdout", type=int, help="held-out size N (0 disables); default per recipe")
    p.add_argument("--eval-every-epoch", action=argparse.BooleanOptionalAction, default=None,
                   help="held-out eval after every epoch (default on when holdout > 0; "
                        "off = epoch 0 and the final epoch only)")
    p.add_argument("--gpu", type=int, help="sets CUDA_VISIBLE_DEVICES before torch is imported")
    p.add_argument("--out", help="results root (default utils.model_io.resolve_results_root())")
    p.add_argument("--exp-id", required=True)
    p.add_argument("--run-name")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--num-workers", type=int, help="DataLoader workers (default base.yaml eval.num_workers)")
    p.add_argument("--keep-all-epochs", action="store_true")
    p.add_argument("--force-restart", action="store_true",
                   help="archive an existing run directory (as <run>.old-<utc>) and start over")
    return p


def _num_tag(v: float) -> str:
    """Compact, filename-safe number: 0.5 -> 0.5, 1.25 -> 1.25, 1e-3 -> 0.001."""
    return f"{v:g}".replace("+", "")


def default_run_name(ds: str, a: argparse.Namespace, base_recipe: dict, resolved: dict,
                     eps: float, eps_default: float, holdout_n: int, holdout_default: int,
                     data_seed: int, data_seed_default: int, train_seed: int) -> str:
    """Deterministic run name: {ds}_{prec}_{defense}_{recipe}[_overrides]_s{seed}[_smoke].

    Only overrides whose value differs from the recipe default get a tag.
    """
    tags: list[str] = []
    if resolved["train_attack"] != base_recipe["train_attack"] or a.pgd_steps is not None:
        tags.append(f"atk-{resolved['train_attack']}"
                    + (str(resolved["pgd_steps"]) if resolved["train_attack"] == "pgd" else ""))
    if a.pgd_alpha is not None:
        tags.append(f"pa{_num_tag(a.pgd_alpha * 255)}")
    for key, on, off in (("random_start", "rs", "nors"), ("project", "proj", "noproj"),
                         ("dequantize_last_blocks", "dq", "nodq")):
        if resolved[key] != base_recipe[key]:
            tags.append(on if resolved[key] else off)
    if float(resolved["clean_mix"]) != float(base_recipe["clean_mix"]):
        tags.append(f"mix{_num_tag(resolved['clean_mix'])}")
    if float(resolved["step_factor"]) != float(base_recipe["step_factor"]):
        tags.append(f"sf{_num_tag(resolved['step_factor'])}")
    if resolved["kd_direction"] != base_recipe["kd_direction"]:
        tags.append("kd" + resolved["kd_direction"].replace("_", ""))
    if abs(eps - eps_default) > 1e-12:
        tags.append(f"eps{_num_tag(round(eps * 255, 3))}")
    if a.defense == "atkd" and a.teacher != "fp32_clean":
        tp = Path(a.teacher)
        tags.append("t-" + re.sub(r"[^A-Za-z0-9.-]+", "-", f"{tp.parent.name}-{tp.stem}")[:48])
    if holdout_n != holdout_default:
        tags.append(f"ho{holdout_n}")
    if data_seed != data_seed_default:
        tags.append(f"d{data_seed}")
    name = f"{ds}_{a.precision}_{a.defense}_{a.recipe}" + "".join("_" + t for t in tags) + f"_s{train_seed}"
    return name + ("_smoke" if a.smoke else "")


def _sha256(path: Path) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Parse, resolve, lock, train; return the process exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    a = build_parser().parse_args(argv)
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)  # before torch is imported

    import yaml

    from utils import results_io
    from utils.exp_config import config_for_dataset
    from utils.model_io import canonical_dataset, resolve_results_root

    dataset = canonical_dataset(a.dataset)
    cfg = config_for_dataset(str(BASE_YAML), dataset)
    with open(REVISION_YAML, "r", encoding="utf-8") as f:
        rev = yaml.safe_load(f)

    if a.defense == "at" and (a.teacher != "fp32_clean" or a.kd_direction is not None):
        print("[train_defense] --teacher / --kd-direction apply to --defense atkd only", file=sys.stderr)
        return EXIT_ERROR

    from defenses.train_v2 import (  # torch is imported from here on
        MissingDependency, ResumeMismatch, RunSpec, resolve_recipe, train,
    )

    overrides = {
        "train_attack": a.train_attack, "pgd_steps": a.pgd_steps, "pgd_alpha": a.pgd_alpha,
        "clean_mix": a.clean_mix, "random_start": a.random_start, "step_factor": a.step_factor,
        "project": a.project, "kd_direction": a.kd_direction, "dequantize_last_blocks": a.dequantize,
    }
    try:
        recipe, applied, notes = resolve_recipe(rev, a.recipe, overrides)
    except ValueError as exc:
        print(f"[train_defense] invalid recipe/overrides: {exc}", file=sys.stderr)
        return EXIT_ERROR
    for n in notes:
        print(f"[train_defense] note: {n}")

    eps_default = float(cfg["defense"]["at_eps"])
    eps = float(a.eps) if a.eps is not None else eps_default
    if a.eps is not None:
        applied["eps"] = eps
    train_seed = int(a.train_seed) if a.train_seed is not None else int(rev["seeds"]["train_seed"])
    data_seed_default = int(rev["seeds"]["data_seed"])
    data_seed = int(a.data_seed) if a.data_seed is not None else data_seed_default
    holdout_default = int(rev["holdout"]["n"]) if recipe["holdout"] else 0
    holdout_n = int(a.holdout) if a.holdout is not None else holdout_default
    if holdout_n < 0:
        print("[train_defense] --holdout must be >= 0", file=sys.stderr)
        return EXIT_ERROR
    eval_every = bool(a.eval_every_epoch) if a.eval_every_epoch is not None else holdout_n > 0
    num_workers = int(a.num_workers) if a.num_workers is not None else int(cfg["eval"]["num_workers"])
    teacher = (a.teacher if a.defense == "atkd" else None)

    base_recipe = rev["recipes"][a.recipe]
    run_name = a.run_name or default_run_name(
        a.dataset, a, base_recipe, recipe, eps, eps_default, holdout_n, holdout_default,
        data_seed, data_seed_default, train_seed)
    root = Path(a.out).expanduser().resolve() if a.out else resolve_results_root()
    try:
        rd = results_io.run_dir(root, a.exp_id, run_name)
    except ValueError as exc:
        print(f"[train_defense] {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(f"[train_defense] run dir: {rd}")

    if a.force_restart and rd.is_dir() and any(rd.iterdir()):
        if results_io.lock_is_live(rd / results_io.LOCK_FILE):
            print(f"[train_defense] --force-restart refused: {rd} is locked by a live process",
                  file=sys.stderr)
            return EXIT_ERROR
        bak = rd.with_name(f"{rd.name}.old-{results_io.utc_stamp()}")
        os.replace(str(rd), str(bak))
        print(f"[train_defense] --force-restart: previous run archived to {bak}")

    spec = RunSpec(
        dataset=dataset, precision=a.precision, defense=a.defense, recipe_name=a.recipe,
        recipe=recipe, overrides=applied, recipe_notes=notes, eps=eps, teacher=teacher,
        train_seed=train_seed, data_seed=data_seed, holdout_n=holdout_n, eval_every_epoch=eval_every,
        smoke=bool(a.smoke), num_workers=num_workers, run_dir=rd, exp_id=a.exp_id, run_name=run_name,
        keep_all_epochs=bool(a.keep_all_epochs), force_restart=bool(a.force_restart), cfg=cfg, rev=rev,
        base_yaml_sha256=_sha256(BASE_YAML), revision_yaml_sha256=_sha256(REVISION_YAML),
        cli=["scripts/train_defense.py"] + argv,
    )

    try:
        lock = results_io.RunLock(rd, info={"kind": "train_defense", "argv": spec.cli}).acquire()
    except results_io.LockBusy as exc:
        print(f"[train_defense] {exc}", file=sys.stderr)
        return EXIT_BUSY
    try:
        code = train(spec, heartbeat=lock.heartbeat)
    except MissingDependency as exc:
        print(f"[train_defense] missing dependency: {exc}", file=sys.stderr)
        results_io.write_failed(rd, exc, traceback.format_exc(), extra={"exit_code": EXIT_MISSING, "argv": spec.cli})
        return EXIT_MISSING
    except ResumeMismatch as exc:
        print(f"[train_defense] {exc}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 - every failure is recorded
        traceback.print_exc()
        results_io.write_failed(rd, exc, traceback.format_exc(), extra={"exit_code": EXIT_ERROR, "argv": spec.cli})
        return EXIT_ERROR
    finally:
        lock.release()
    return code


if __name__ == "__main__":
    sys.exit(main())
