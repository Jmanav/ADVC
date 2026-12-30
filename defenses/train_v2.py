"""
defenses/train_v2.py

Recipe-driven AT / AT+KD trainer for the Dec 2026 revision (scripts/train_defense.py).

The legacy defenses (defenses/adversarial_training.py, defenses/at_kd.py) are NOT
used or modified. This module re-implements their training loop so that

  * recipe `paper` (configs/revision.yaml) is Section 1 as written: last N blocks
    + head dequantised to FP32 and fully trainable, FGSM-RS (step eps,
    projected), 50 % clean / 50 % adversarial batches, split CE, per-step
    linear warmup, a held-out train slice evaluated every epoch;
  * recipes `july_imagenette` / `july_tiny` reproduce the training semantics of
    the code behind the published rows (bac7982 / f599193), including the
    global-RNG consumption order (see `LEGACY_RNG_RECIPES` and docs in
    scripts/train_defense.py).

Every hyperparameter comes from configs/base.yaml (defense.*, at_kd.*, dataset.*)
or configs/revision.yaml (recipes, pgd_at, holdout, seeds, smoke). Compression is
always applied before the defense (the model comes from load_model). The AT+KD
teacher is always eval(), requires_grad_(False) and run under torch.no_grad().

Per-batch algorithm (all perturbation arithmetic in [0, 1] pixel space; the
model always receives ImageNet-normalised tensors):
  1. n_clean = int(round(B * clean_mix)); x[:n_clean] stays clean, the rest is
     perturbed by the adversary against the CURRENT student (model in eval()
     for the input gradient, restored to train() afterwards).
  2. One forward of the student (train() mode) on the concatenated batch.
  3. L_AT = CE(z, y) over the batch ("batch_mean", July) or
     0.5*CE(z_clean, y_clean) + 0.5*CE(z_adv, y_adv) ("split"; one part empty ->
     plain CE of the other).
  4. AT+KD: the frozen teacher sees the SAME mixed batch; L = alpha*L_AT +
     (1-alpha)*tau^2*KL, KL "batchmean" over the full batch, t_s = KL(p_T||p_S)
     (July, F.kl_div(log p_S, p_T)), s_t = KL(p_S||p_T).
  5. AdamW step; per-step LR schedule step for warmup "linear".
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging

import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from defenses.common import fgsm_rs  # noqa: E402
from models.loader import (  # noqa: E402
    count_params,
    dequantize_last_blocks,
    load_trainable_state_dict,
)
from utils.datasets import (  # noqa: E402
    build_eval_transform,
    build_remapped_folder,
    build_train_transform,
)
from utils.seeding import attack_seed, seed_everything  # noqa: E402

# ── Constants (diagnostics only; no training hyperparameter lives here) ──────

RECIPE_KEYS = (
    "train_attack", "random_start", "step_factor", "project", "clean_mix", "loss",
    "dequantize_last_blocks", "num_trainable_blocks", "kd_direction", "warmup", "holdout",
)
TRAIN_ATTACKS = ("fgsm", "fgsm_rs", "pgd")

# Recipes whose data order / augmentation / random starts are drawn from the
# GLOBAL torch RNG exactly as the July code did (DataLoader without generator,
# July sanity-check batch, July 500-image clean-acc guard on train-transform
# images in the main process). `baseline_guard`: the July code measured the
# guard once before epoch 1 (f599193, after e0a6c82) or not (bac7982).
LEGACY_RNG_RECIPES: dict[str, dict] = {
    "july_imagenette": {"baseline_guard": False, "commit": "bac7982"},
    "july_tiny": {"baseline_guard": True, "commit": "f599193"},
}
LEGACY_GUARD_N = 500          # July: Subset(train_loader.dataset, range(500))
CLEAN_DROP_WARN = 0.15        # CLAUDE.md guardrail: absolute clean-acc drop (as July)
PGD_ZERO_FLAG = 0.01          # held-out PGD acc at or below this = "PGD ~ 0" flag
LEGACY_CHECK_TOL = 0.10       # July _check_fgsm_perturbation: L-inf within eps +-10 %
PROJECT_CHECK_TOL = 1e-4      # projected adversaries: L-inf <= eps + tol (float rounding)

EXIT_OK, EXIT_ERROR, EXIT_MISSING, EXIT_DEADLINE = 0, 1, 3, 4


class MissingDependency(RuntimeError):
    """A required input (teacher checkpoint, data dir, fine-tuned base, GPU) is absent -> exit 3."""


class ResumeMismatch(RuntimeError):
    """An existing run directory belongs to different arguments -> exit 1."""


# ── Small helpers ─────────────────────────────────────────────────────────────

class _LogitsWrapper(nn.Module):
    """Plain-tensor view of a model (unwraps `.logits`), as the legacy defenses'
    _LogitsWrapper: torchattacks binds to this. Its own `training` flag stays
    True, so torchattacks' _recover_model_mode calls train() on the wrapped
    model after every attack -- exactly the July behaviour."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return out.logits if hasattr(out, "logits") else out


def logits_of(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Forward and return float32 logits (unwraps `.logits`; no-op cast for fp32)."""
    out = model(x)
    out = out.logits if hasattr(out, "logits") else out
    return out.float()


def _ce_float(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy on float32 logits (loss_fn for defenses.common.fgsm_rs)."""
    return F.cross_entropy(logits.float(), labels)


def parse_eps(text: str | float | None, default: float) -> float:
    """Parse an epsilon given as a float ("0.0314") or a fraction ("8/255")."""
    if text is None:
        return float(default)
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip()
    if "/" in s:
        num, den = s.split("/", 1)
        return float(num) / float(den)
    return float(s)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """sha256 hex digest of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_indices(indices: list[int]) -> str:
    """sha256 of an index list (comma-joined decimal), for the held-out slice."""
    return hashlib.sha256(",".join(str(int(i)) for i in indices).encode("ascii")).hexdigest()


def _cuda_index(device: torch.device) -> int:
    """CUDA device index of `device` (current device if unspecified)."""
    return device.index if device.index is not None else torch.cuda.current_device()


def _fork_rng(device: torch.device):
    """Context manager: save/restore the CPU and this CUDA device's RNG state."""
    devs = [_cuda_index(device)] if device.type == "cuda" else []
    return torch.random.fork_rng(devices=devs)


def _seed_worker(worker_id: int) -> None:  # noqa: ARG001
    """DataLoader worker_init_fn: seed numpy/random from the worker's torch seed
    (torch sets it to base_seed + worker_id, base_seed drawn from the loader's
    train_seed generator)."""
    s = torch.initial_seed() % (2 ** 32)
    random.seed(s)
    try:
        import numpy as np

        np.random.seed(s)
    except ImportError:
        pass


def install_bnb_log_filter(counts: dict) -> None:
    """Count-and-drop bnb 0.50.2's per-forward "MatMul8bitLt: inputs will be cast"
    log line (utils/runlog.py patterns), which would otherwise print every step."""
    try:
        from utils.runlog import SUPPRESSED_LOGGERS, _CountingLogFilter

        flt = _CountingLogFilter(counts)
        for name in SUPPRESSED_LOGGERS:
            logging.getLogger(name).addFilter(flt)
    except Exception as exc:  # pragma: no cover - logging only
        print(f"[train_v2] could not install bnb log filter: {exc}")


# ── Recipe resolution ─────────────────────────────────────────────────────────

def resolve_recipe(rev_cfg: dict, name: str, overrides: dict) -> tuple[dict, dict, list[str]]:
    """Return (resolved recipe, applied overrides, notes).

    Args:
        rev_cfg:   Parsed configs/revision.yaml.
        name:      Recipe name under `recipes`.
        overrides: {recipe_key or pgd_steps/pgd_alpha: value or None}; None = not given.

    Returns:
        resolved: recipe dict plus pgd_steps / pgd_alpha_factor / pgd_alpha /
                  pgd_random_start (filled from revision.yaml pgd_at).
        applied:  the overrides that were given (recorded verbatim).
        notes:    human-readable notes on ignored / forced fields.

    Raises:
        ValueError: unknown recipe, invalid values or contradictory overrides.
    """
    recipes = rev_cfg.get("recipes", {})
    if name not in recipes:
        raise ValueError(f"unknown recipe {name!r}; known: {sorted(recipes)}")
    base = dict(recipes[name])
    missing = [k for k in RECIPE_KEYS if k not in base]
    if missing:
        raise ValueError(f"recipe {name!r} lacks keys {missing} in configs/revision.yaml")
    applied = {k: v for k, v in overrides.items() if v is not None}
    unknown = [k for k in applied if k not in RECIPE_KEYS + ("pgd_steps", "pgd_alpha")]
    if unknown:
        raise ValueError(f"unknown override keys {unknown}")
    r = {**base, **{k: v for k, v in applied.items() if k in RECIPE_KEYS}}
    notes: list[str] = []

    pgd_at = rev_cfg["pgd_at"]
    r["pgd_steps"] = int(applied.get("pgd_steps", pgd_at["steps"]))
    r["pgd_alpha_factor"] = float(pgd_at["alpha_factor"])
    r["pgd_alpha"] = applied.get("pgd_alpha")  # absolute pixel-space alpha, or None
    r["pgd_random_start"] = bool(pgd_at["random_start"])

    if r["train_attack"] not in TRAIN_ATTACKS:
        raise ValueError(f"train_attack must be one of {TRAIN_ATTACKS}, got {r['train_attack']!r}")
    if r["train_attack"] == "fgsm" and r["random_start"]:
        if applied.get("random_start") is True:
            raise ValueError("--train-attack fgsm takes no random start; use --train-attack fgsm_rs")
        notes.append("train_attack=fgsm: random_start forced False (plain FGSM from the clean image)")
        r["random_start"] = False
    if r["train_attack"] == "pgd":
        notes.append("train_attack=pgd: random_start/step_factor/project fields are ignored; "
                     "pgd_at.random_start and projection onto B_inf(x, eps) apply")
        if r["pgd_steps"] < 1:
            raise ValueError("--pgd-steps must be >= 1")
    elif "pgd_steps" in applied or "pgd_alpha" in applied:
        raise ValueError("--pgd-steps/--pgd-alpha need --train-attack pgd")
    c = float(r["clean_mix"])
    if not 0.0 <= c < 1.0:
        raise ValueError(f"clean_mix must be in [0, 1), got {c}")
    r["clean_mix"] = c
    r["step_factor"] = float(r["step_factor"])
    if r["step_factor"] <= 0:
        raise ValueError("step_factor must be > 0")
    if r["loss"] not in ("split", "batch_mean"):
        raise ValueError(f"loss must be split|batch_mean, got {r['loss']!r}")
    if r["warmup"] not in ("linear", "lr_div10"):
        raise ValueError(f"warmup must be linear|lr_div10, got {r['warmup']!r}")
    if r["kd_direction"] not in ("t_s", "s_t"):
        raise ValueError(f"kd_direction must be t_s|s_t, got {r['kd_direction']!r}")
    r["num_trainable_blocks"] = int(r["num_trainable_blocks"])
    r["dequantize_last_blocks"] = bool(r["dequantize_last_blocks"])
    r["random_start"] = bool(r["random_start"])
    r["project"] = bool(r["project"])
    return r, applied, notes


# ── Trainable parameters ──────────────────────────────────────────────────────

def _blocks_of(model: nn.Module):
    """Transformer block list, with the legacy _freeze_backbone detection order."""
    if hasattr(model, "vit") and hasattr(model.vit, "encoder"):
        return model.vit.encoder.layer
    if hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        return model.encoder.layer
    if hasattr(model, "blocks"):
        return model.blocks
    raise ValueError("Cannot detect model architecture: expected model.vit.encoder.layer, "
                     "model.encoder.layer, or model.blocks.")


def _head_of(model: nn.Module) -> nn.Module:
    """The classifier head (timm get_classifier() / .head)."""
    if hasattr(model, "get_classifier"):
        return model.get_classifier()
    if hasattr(model, "head"):
        return model.head
    raise ValueError("model has no classifier head (get_classifier / head)")


_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def legacy_freeze(model: nn.Module, num_unfrozen_blocks: int) -> None:
    """Exact copy of defenses/adversarial_training.py:_freeze_backbone (also
    bac7982 / f599193 and at_kd.py, which hard-codes 4): freeze every float
    parameter, then unfreeze float params of the last N blocks and every
    parameter whose name contains "classifier" or "head". Integer (quantised)
    weights are skipped, so at INT8/INT4 only LayerNorm affine terms and biases
    train (~21k parameters)."""
    blocks = _blocks_of(model)
    for param in model.parameters():
        if param.dtype in _FLOAT_DTYPES:
            param.requires_grad = False
    unfrozen = list(blocks)[-num_unfrozen_blocks:] if num_unfrozen_blocks > 0 else []
    for block in unfrozen:
        for param in block.parameters():
            if param.dtype in _FLOAT_DTYPES:
                param.requires_grad = True
    for name, param in model.named_parameters():
        if "classifier" in name or "head" in name:
            if param.dtype in _FLOAT_DTYPES:
                param.requires_grad = True


def dequant_freeze(model: nn.Module, num_blocks: int) -> list[str]:
    """Freeze everything, then unfreeze ALL parameters of the last N blocks and
    of the classifier head (the final `norm` stays frozen, as in July).

    Returns:
        Names of parameters in those modules that are not floating point (left
        frozen; non-empty means the dequantisation did not cover them).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    blocks = list(_blocks_of(model))
    mods = (blocks[-num_blocks:] if num_blocks > 0 else []) + [_head_of(model)]
    names = {id(m): n for n, m in model.named_modules()}
    bad: list[str] = []
    for m in mods:
        for pn, p in m.named_parameters():
            if p.dtype in _FLOAT_DTYPES:
                p.requires_grad_(True)
            else:
                bad.append(f"{names.get(id(m), '?')}.{pn} ({p.dtype})")
    return bad


def expected_trainable(model: nn.Module, num_blocks: int) -> int:
    """LOGICAL parameter count of the last N blocks + head, measured on the model
    BEFORE dequantisation (count_params: Params4bit counted out*in, INT8 padding
    rows excluded). Equals the FP32 count: 7,482,856 (1000-way) / 7,174,856 (200-way)."""
    blocks = list(_blocks_of(model))
    n = sum(count_params(b)["total"] for b in (blocks[-num_blocks:] if num_blocks > 0 else []))
    return int(n + count_params(_head_of(model))["total"])


def trainable_count(model: nn.Module) -> int:
    """Number of elements in parameters with requires_grad=True."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ── Data ──────────────────────────────────────────────────────────────────────

@dataclass
class TrainData:
    """Training subset, held-out slice and their provenance."""

    train_set: Subset
    train_indices: list[int]
    holdout_set: Optional[Subset]
    holdout_indices: list[int]          # indices evaluated (smoke: truncated)
    holdout_indices_full: list[int]     # indices excluded from training
    holdout_sha256: Optional[str]       # sha of holdout_indices_full
    n_train_folder: int


def build_train_data(
    cfg: dict,
    *,
    legacy_perm_seed: int,
    holdout_n: int,
    data_seed: int,
    train_limit: Optional[int] = None,
    holdout_limit: Optional[int] = None,
) -> TrainData:
    """Build the training subset and the held-out slice of the TRAIN split.

    Training indices: exactly the July subset (eval_phase2_at.py:build_train_loader):
    randperm(len(train), generator seeded base.yaml `seed`)[:train_subset_size],
    then the held-out indices are removed (order preserved). Held-out slice:
    the first `holdout_n` of randperm(len(train), generator seeded data_seed),
    independent of train_seed, evaluated with the EVAL transform from a second
    ImageFolder over the same directory.

    Args:
        cfg: base.yaml config with the dataset active.
        legacy_perm_seed: seed of the July train-subset permutation (base.yaml seed).
        holdout_n: held-out size (0 disables).
        data_seed: seed for the held-out permutation.
        train_limit: smoke only: keep the first K training indices.
        holdout_limit: smoke only: evaluate the first K held-out indices
            (all holdout_n stay excluded from training).

    Returns:
        TrainData.

    Raises:
        MissingDependency: the train directory does not exist.
    """
    ds_cfg = cfg["dataset"]
    from models.loader import resolve_data_path

    train_dir = resolve_data_path(_ROOT, ds_cfg["train_dir"])
    if not Path(train_dir).is_dir():
        raise MissingDependency(f"train_dir not found: {train_dir} (prepare the dataset first)")
    full = build_remapped_folder(ds_cfg["train_dir"], build_train_transform(cfg), cfg)
    n_all = len(full)
    g = torch.Generator()
    g.manual_seed(int(legacy_perm_seed))
    n_sub = min(int(ds_cfg["train_subset_size"]), n_all)
    perm = torch.randperm(n_all, generator=g)[:n_sub].tolist()

    hold_full: list[int] = []
    if holdout_n > 0:
        gh = torch.Generator()
        gh.manual_seed(int(data_seed))
        hold_full = torch.randperm(n_all, generator=gh)[: int(holdout_n)].tolist()
    hold_set = set(hold_full)
    train_idx = [i for i in perm if i not in hold_set]
    if train_limit is not None:
        train_idx = train_idx[: int(train_limit)]
    hold_eval = hold_full[: int(holdout_limit)] if holdout_limit is not None else list(hold_full)

    holdout_subset = None
    if hold_eval:
        ev = build_remapped_folder(ds_cfg["train_dir"], build_eval_transform(cfg), cfg)
        if ev.samples != full.samples:
            raise RuntimeError("held-out ImageFolder does not match the training ImageFolder")
        holdout_subset = Subset(ev, hold_eval)
    return TrainData(
        train_set=Subset(full, train_idx),
        train_indices=train_idx,
        holdout_set=holdout_subset,
        holdout_indices=hold_eval,
        holdout_indices_full=hold_full,
        holdout_sha256=sha256_indices(hold_full) if hold_full else None,
        n_train_folder=n_all,
    )


def make_train_loader(
    train_set: Subset,
    batch_size: int,
    num_workers: int,
    legacy_rng: bool,
    train_seed: int,
    pin_memory: bool,
) -> tuple[DataLoader, Optional[torch.Generator]]:
    """Shuffled training DataLoader.

    legacy_rng: no generator (shuffle order and worker seeds from the GLOBAL
    torch RNG, seeded with train_seed just before training), as July.
    Otherwise: a torch.Generator seeded train_seed drives the shuffle and the
    worker base seed; _seed_worker seeds numpy/random in each worker.
    """
    if legacy_rng:
        return DataLoader(train_set, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=pin_memory), None
    g = torch.Generator()
    g.manual_seed(int(train_seed))
    return DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                      pin_memory=pin_memory, generator=g, worker_init_fn=_seed_worker), g


# ── Adversary ─────────────────────────────────────────────────────────────────

class Adversary:
    """Training-time adversary bound to the student.

    * fgsm / fgsm_rs with project=False: the July path. Optional uniform random
      start in pixel space (exactly f599193: clamp(px+U(-eps,eps)) then
      re-normalise), then torchattacks.FGSM(eps=step) with
      set_normalization_used (bac7982 / f599193), i.e. x1 = clamp(x0 + step *
      sign(grad), 0, 1) with NO projection (can reach eps + step).
    * fgsm_rs with project=True and random_start: defenses/common.py:fgsm_rs
      (alpha = step), projection onto B_inf(x, eps), clamp [0, 1].
    * fgsm (or fgsm_rs without random start) with project=True: one signed step
      of size `step` from the clean image, projected, clamped.
    * pgd: attacks/pgd_logged.py (K steps, alpha, random start per pgd_at,
      projection, clamp; float32 logits).
    The input gradient is always taken with the model in eval() mode; the mode
    is restored to train() by every path.
    """

    def __init__(self, model: nn.Module, recipe: dict, eps: float, mean: list, std: list,
                 device: torch.device) -> None:
        self.model = model
        self.kind = recipe["train_attack"]
        self.eps = float(eps)
        self.random_start = bool(recipe["random_start"]) and self.kind == "fgsm_rs"
        self.project = bool(recipe["project"])
        self.step = float(recipe["step_factor"]) * self.eps
        self.mean = list(mean)
        self.std = list(std)
        self.mean_t = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std_t = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.pgd_steps = int(recipe["pgd_steps"])
        a = recipe.get("pgd_alpha")
        self.pgd_alpha = float(a) if a is not None else float(recipe["pgd_alpha_factor"]) * self.eps
        self.pgd_random_start = bool(recipe["pgd_random_start"])
        self.legacy = self.kind in ("fgsm", "fgsm_rs") and not self.project
        self._ta = None
        if self.legacy:
            import torchattacks

            self._ta = torchattacks.FGSM(_LogitsWrapper(model), eps=self.step)
            self._ta.set_normalization_used(mean=self.mean, std=self.std)

    def describe(self) -> dict:
        """Resolved adversary parameters for meta / metrics.json."""
        d = {"kind": self.kind, "eps": self.eps, "grad_mode": "eval"}
        if self.kind == "pgd":
            d.update(steps=self.pgd_steps, alpha=self.pgd_alpha, random_start=self.pgd_random_start,
                     project=True, impl="attacks.pgd_logged")
        else:
            d.update(step=self.step, random_start=self.random_start, project=self.project,
                     impl=("torchattacks.FGSM (July path)" if self.legacy
                           else ("defenses.common.fgsm_rs" if self.random_start
                                 else "train_v2._fgsm_from_clean")))
        return d

    def _fgsm_from_clean(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        px = (x * self.std_t + self.mean_t).clamp(0.0, 1.0).detach()
        was = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad():
                xx = px.clone().requires_grad_(True)
                loss = F.cross_entropy(logits_of(self.model, (xx - self.mean_t) / self.std_t), y)
                g = torch.autograd.grad(loss, xx)[0]
        finally:
            self.model.train(was)
        x1 = px + self.step * g.sign()
        if self.project:
            x1 = torch.min(torch.max(x1, px - self.eps), px + self.eps)
        return ((x1.clamp(0.0, 1.0) - self.mean_t) / self.std_t).detach()

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return the normalised adversarial batch for normalised input x."""
        if self.kind == "pgd":
            from attacks.pgd_logged import pgd_logged

            adv, _ = pgd_logged(self.model, x, y, self.eps, self.pgd_alpha, self.pgd_steps,
                                self.mean, self.std, random_start=self.pgd_random_start)
            return adv
        if self.legacy:
            x_in = x
            if self.random_start:
                # f599193:defenses/adversarial_training.py:483-487, verbatim.
                adv_px = (x * self.std_t + self.mean_t).clamp(0.0, 1.0)
                delta = torch.empty_like(adv_px).uniform_(-self.eps, self.eps)
                rs_px = (adv_px + delta).clamp(0.0, 1.0)
                x_in = (rs_px - self.mean_t) / self.std_t
            return self._ta(x_in, y)
        if self.random_start:
            return fgsm_rs(self.model, x, y, eps=self.eps, alpha=self.step,
                           mean=self.mean_t, std=self.std_t, loss_fn=_ce_float, project=True)
        return self._fgsm_from_clean(x, y)


def pixel_linf(adv: torch.Tensor, x: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor) -> float:
    """Pixel-space L-inf distance between two normalised batches."""
    a = (adv * std_t + mean_t).clamp(0.0, 1.0)
    b = (x * std_t + mean_t).clamp(0.0, 1.0)
    return float((a - b).abs().max().item())


# ── Losses ────────────────────────────────────────────────────────────────────

def at_loss(z: torch.Tensor, y: torch.Tensor, n_clean: int, mode: str) -> tuple[torch.Tensor, dict]:
    """Adversarial-training loss and its logged components.

    Args:
        z: float32 student logits for the mixed batch (clean part first).
        y: labels.
        n_clean: size of the clean part.
        mode: "batch_mean" (July: CE over the whole batch) or "split".

    Returns:
        (loss, {"ce_clean": float|None, "ce_adv": float|None})
    """
    B = z.size(0)
    ce_c = F.cross_entropy(z[:n_clean], y[:n_clean]) if n_clean > 0 else None
    ce_a = F.cross_entropy(z[n_clean:], y[n_clean:]) if n_clean < B else None
    if mode == "batch_mean":
        loss = F.cross_entropy(z, y)
    elif ce_c is None:
        loss = ce_a
    elif ce_a is None:
        loss = ce_c
    else:
        loss = 0.5 * ce_c + 0.5 * ce_a
    comps = {"ce_clean": None if ce_c is None else float(ce_c.detach().item()),
             "ce_adv": None if ce_a is None else float(ce_a.detach().item())}
    return loss, comps


def kd_kl(z_s: torch.Tensor, z_t: torch.Tensor, tau: float, direction: str) -> torch.Tensor:
    """KL term of AT+KD (without the tau^2 factor), reduction batchmean.

    t_s: F.kl_div(log_softmax(z_s/tau), softmax(z_t/tau)) = KL(p_T || p_S), the
         July nn.KLDivLoss(reduction="batchmean") call (at_kd.py).
    s_t: KL(p_S || p_T) = sum p_S (log p_S - log p_T) / B, computed explicitly.
    """
    if direction == "t_s":
        return F.kl_div(F.log_softmax(z_s / tau, dim=1), F.softmax(z_t / tau, dim=1),
                        reduction="batchmean")
    log_ps = F.log_softmax(z_s / tau, dim=1)
    log_pt = F.log_softmax(z_t / tau, dim=1)
    return (log_ps.exp() * (log_ps - log_pt)).sum(dim=1).mean()


# ── Evaluation ────────────────────────────────────────────────────────────────

def legacy_guard_clean_acc(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """July _measure_clean_acc, verbatim semantics: eval(), no_grad, argmax over all
    logits on the given loader (500 TRAIN-transform images, num_workers=0, so the
    augmentation draws from the GLOBAL RNG in the main process), mode restored."""
    was = model.training
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            if hasattr(out, "logits"):
                out = out.logits
            correct += (out.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    if was:
        model.train()
    return correct / total if total > 0 else 0.0


def evaluate_holdout(
    model: nn.Module,
    loader: DataLoader,
    *,
    eps: float,
    pgd_steps: int,
    pgd_alpha: float,
    mean: list,
    std: list,
    attack_seed_base: int,
    device: torch.device,
    restrict_idx: Optional[list[int]] = None,
    desc: str = "holdout",
) -> dict:
    """Clean / FGSM / PGD-K accuracy on the held-out slice (eval transform).

    Runs inside fork_rng, so the training RNG streams are untouched. FGSM =
    pgd_logged(steps=1, alpha=eps, no random start) = torchattacks FGSM. PGD:
    random start, torch.manual_seed(attack_seed(attack_seed_base, batch)) before
    each batch (independent of train_seed). Predictions: argmax over all logits
    (1000-way for Imagenette); `restrict_idx` adds restricted-argmax metrics.
    """
    from attacks.pgd_logged import pgd_logged
    from utils.metrics_v2 import compute_metrics, restrict_argmax

    was = model.training
    model.eval()
    ys: list[torch.Tensor] = []
    pc: list[torch.Tensor] = []
    pf: list[torch.Tensor] = []
    pp: list[torch.Tensor] = []
    rc: list = []
    rf: list = []
    rp: list = []
    t0 = time.time()
    with _fork_rng(device):
        for b, (x, y) in enumerate(tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)):
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                zc = logits_of(model, x)
            adv_f, _ = pgd_logged(model, x, y, eps, eps, 1, mean, std, random_start=False)
            with torch.no_grad():
                zf = logits_of(model, adv_f)
            torch.manual_seed(attack_seed(attack_seed_base, b))
            adv_p, _ = pgd_logged(model, x, y, eps, pgd_alpha, pgd_steps, mean, std, random_start=True)
            with torch.no_grad():
                zp = logits_of(model, adv_p)
            ys.append(y.cpu())
            pc.append(zc.argmax(1).cpu())
            pf.append(zf.argmax(1).cpu())
            pp.append(zp.argmax(1).cpu())
            if restrict_idx:
                rc.append(restrict_argmax(zc, restrict_idx))
                rf.append(restrict_argmax(zf, restrict_idx))
                rp.append(restrict_argmax(zp, restrict_idx))
    model.train(was)
    labels = torch.cat(ys).numpy()
    clean = torch.cat(pc).numpy()
    m_f = compute_metrics(labels, clean, torch.cat(pf).numpy())
    m_p = compute_metrics(labels, clean, torch.cat(pp).numpy())
    out = {
        "n": int(labels.shape[0]),
        "clean_acc": m_f["clean_acc"],
        "fgsm_acc": m_f["robust_acc"],
        "pgd_acc": m_p["robust_acc"],
        "eps": float(eps),
        "pgd_steps": int(pgd_steps),
        "pgd_alpha": float(pgd_alpha),
        "attack_seed_base": int(attack_seed_base),
        "prediction": "argmax over all logits",
        "fgsm": m_f,
        "pgd": m_p,
        "wall_s": round(time.time() - t0, 2),
    }
    if restrict_idx:
        import numpy as np

        rcl = np.concatenate(rc)
        r_f = compute_metrics(labels, rcl, np.concatenate(rf))
        r_p = compute_metrics(labels, rcl, np.concatenate(rp))
        out["restricted10"] = {"clean_acc": r_f["clean_acc"], "fgsm_acc": r_f["robust_acc"],
                               "pgd_acc": r_p["robust_acc"], "fgsm": r_f, "pgd": r_p}
    return out


# ── epochs.jsonl ──────────────────────────────────────────────────────────────

def read_epochs(path: Path, max_epoch: Optional[int] = None) -> list[dict]:
    """Read epochs.jsonl; drop a malformed (partial) trailing line and, when
    max_epoch is given, records of epochs > max_epoch (their checkpoint was not
    saved). Rewrites the file atomically if anything was dropped."""
    if not path.is_file():
        return []
    good: list[dict] = []
    dropped = False
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for ln in lines:
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            dropped = True
            continue
        if max_epoch is not None and int(rec.get("epoch", -1)) > max_epoch:
            dropped = True
            continue
        good.append(rec)
    if dropped:
        from utils.runlog import atomic_write_text

        atomic_write_text(path, "".join(json.dumps(r) + "\n" for r in good))
        print(f"[train_v2] epochs.jsonl: dropped partial/stale lines, kept {len(good)}")
    return good


def append_epoch(path: Path, rec: dict) -> None:
    """Append one JSON line and fsync."""
    from utils.runlog import to_jsonable

    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(to_jsonable(rec)) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ── Run specification ─────────────────────────────────────────────────────────

@dataclass
class RunSpec:
    """Everything train() needs, fully resolved by scripts/train_defense.py."""

    dataset: str                    # base.yaml dataset name ("imagenette" | "tiny-imagenet")
    precision: str
    defense: str                    # "at" | "atkd"
    recipe_name: str
    recipe: dict
    overrides: dict
    recipe_notes: list
    eps: float
    teacher: Optional[str]          # "fp32_clean" | path | None (at)
    train_seed: int
    data_seed: int
    holdout_n: int
    eval_every_epoch: bool
    smoke: bool
    num_workers: int
    run_dir: Path
    exp_id: str
    run_name: str
    keep_all_epochs: bool
    force_restart: bool
    cfg: dict
    rev: dict
    base_yaml_sha256: str
    revision_yaml_sha256: str
    cli: list = field(default_factory=list)

    @property
    def legacy_rng(self) -> bool:
        """True for the july_* recipes (global-RNG data order, July guard)."""
        return self.recipe_name in LEGACY_RNG_RECIPES

    def hyper(self) -> dict:
        """Training hyperparameters taken from base.yaml / revision.yaml."""
        d = self.cfg["defense"]
        epochs = int(self.rev["smoke"]["epochs"]) if self.smoke else int(d["epochs"])
        if epochs > int(d["epochs"]):
            raise ValueError(f"epochs {epochs} > base.yaml defense.epochs {d['epochs']}")
        lr = d["lr"][self.precision] if isinstance(d["lr"], dict) else d["lr"]
        h = {
            "epochs": epochs,
            "optimizer": str(d.get("optimizer", "adamw")),
            "lr": float(lr),
            "weight_decay": float(d["weight_decay"]),
            "warmup_epochs": int(d.get("warmup_epochs", 1)),
            "batch_size": int(d["batch_size"]),
            "eval_batch_size": int(self.rev["eval"]["batch_size"]),
            "holdout_pgd_steps": int(self.rev["smoke"]["pgd_steps"]) if self.smoke
            else int(self.rev["holdout"]["pgd_steps"]),
            "holdout_pgd_alpha": float(self.rev["holdout"]["pgd_alpha_factor"]) * self.eps,
            "attack_seed": int(self.rev["seeds"]["attack_seed"]),
            "legacy_perm_seed": int(self.cfg["seed"]),
        }
        if h["optimizer"].lower() != "adamw":
            raise ValueError(f"only AdamW is implemented (base.yaml defense.optimizer={h['optimizer']})")
        if self.defense == "atkd":
            h["kd_alpha"] = float(self.cfg["at_kd"]["alpha"])
            h["kd_tau"] = float(self.cfg["at_kd"]["temperature"])
        return h

    def signature(self, holdout_sha: Optional[str], teacher_sha: Optional[str]) -> dict:
        """The fields a resumed run must match exactly."""
        return {
            "dataset": self.dataset, "precision": self.precision, "defense": self.defense,
            "recipe_name": self.recipe_name, "recipe": self.recipe, "eps": self.eps,
            "train_seed": self.train_seed, "data_seed": self.data_seed,
            "holdout_n": self.holdout_n, "holdout_sha256": holdout_sha,
            "eval_every_epoch": self.eval_every_epoch, "smoke": self.smoke,
            "num_workers": self.num_workers,
            # teacher identity = kind + file hash (a path given relative vs absolute still matches)
            "teacher": (None if self.defense != "atkd" else
                        "fp32_clean" if self.teacher in (None, "fp32_clean") else "checkpoint"),
            "teacher_sha256": teacher_sha,
            "hyper": self.hyper(),
        }


# ── Checkpoint I/O (thin layer over utils/model_io.py) ────────────────────────

def _save(path: Path, model: nn.Module, meta: dict, epoch: int, optimizer=None, scheduler=None,
          rng: bool = False) -> None:
    """utils.model_io.save_slim_checkpoint (advc_slim_v1, atomic tmp + os.replace)."""
    from utils.model_io import save_slim_checkpoint

    save_slim_checkpoint(str(path), model=model, meta=meta, optimizer=optimizer,
                         scheduler=scheduler, rng=rng, epoch=epoch)


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copy src to dst via a same-directory temp file + os.replace."""
    tmp = dst.with_name(dst.name + ".copy.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _read_ckpt(path: Path) -> dict:
    """utils.model_io.read_slim_checkpoint on CPU: {"format", "meta", "epoch",
    "trainable", "optimizer", "scheduler", "rng"}."""
    from utils.model_io import read_slim_checkpoint

    return read_slim_checkpoint(path, map_location="cpu")


def _sig_json(sig: Any) -> str:
    """Canonical JSON of a signature for equality tests."""
    return json.dumps(sig, sort_keys=True, default=str)


# Recorded in the signature but NOT compared on resume / done detection: the
# DataLoader worker count only changes which worker draws which augmentation
# (it may legitimately differ between Kaggle sessions); a change is printed.
SIG_IGNORED_KEYS = ("num_workers",)


def _sig_diff(old: dict, new: dict, ignore: tuple = ()) -> list[str]:
    """Signature fields whose values differ (keys in SIG_IGNORED_KEYS + `ignore` skipped)."""
    skip = set(SIG_IGNORED_KEYS) | set(ignore)
    return sorted(k for k in set(old) | set(new)
                  if k not in skip and _sig_json(old.get(k)) != _sig_json(new.get(k)))


# ── Main training entry ───────────────────────────────────────────────────────

def train(spec: RunSpec, heartbeat: Optional[Callable[[dict], None]] = None) -> int:  # noqa: C901
    """Train one defended model; returns an exit code (0 done, 4 deadline).

    The caller (scripts/train_defense.py) holds the run-directory lock and has
    already archived the directory for --force-restart.

    Args:
        spec: Fully resolved run specification.
        heartbeat: Optional progress callback (results_io.RunLock.heartbeat; it
            rate-limits itself), called once per training batch.

    Raises:
        MissingDependency, ResumeMismatch, and any runtime error (the caller maps
        them to exit codes 3 / 1 and writes failed.json).
    """
    from utils import results_io
    from utils.model_io import load_defended_model, load_undefended_model
    from utils.runlog import git_info

    hb = heartbeat or (lambda progress: None)
    t_start = time.time()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cfg, rev, r = spec.cfg, spec.rev, spec.recipe
    hyper = spec.hyper()
    run_dir = spec.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_last = run_dir / "ckpt_last.pt"
    epochs_path = run_dir / "epochs.jsonl"
    metrics_path = run_dir / results_io.METRICS_FILE
    E = hyper["epochs"]

    # ── done: exit 0 before touching the GPU, the data or the teacher ────────
    # (holdout / teacher hashes need the data dir / teacher file, so they are
    # not compared here; every other signature field is.)
    if metrics_path.is_file():
        done = results_io.read_metrics(run_dir) or {}
        old_sig = done.get("signature")
        if old_sig is not None:
            diff = _sig_diff(old_sig, spec.signature(None, None),
                             ignore=("holdout_sha256", "teacher_sha256"))
            if diff:
                raise ResumeMismatch(f"{metrics_path} exists for different arguments (fields: {diff}); "
                                     "use another --run-name / --exp-id, or --force-restart")
        print(f"[train_v2] done: {metrics_path} exists")
        print("ADVC_STATUS: skipped", flush=True)
        return EXIT_OK

    if not torch.cuda.is_available():
        raise MissingDependency("CUDA GPU not available; this trainer is GPU-only (bitsandbytes, T4).")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    dev_str = f"cuda:{device.index}"
    warn_counts: dict = {}
    install_bnb_log_filter(warn_counts)

    # ── teacher spec / hash (part of the resume signature) ───────────────────
    teacher_sha: Optional[str] = None
    teacher_desc: Optional[dict] = None
    if spec.defense == "atkd":
        if spec.teacher in (None, "fp32_clean"):
            from models.loader import _resolve_finetuned_path

            try:
                ft = _resolve_finetuned_path(cfg)  # None for Imagenette (pretrained timm head)
            except FileNotFoundError as exc:
                raise MissingDependency(str(exc)) from exc
            teacher_sha = sha256_file(ft) if ft is not None else None
            teacher_desc = {"kind": "fp32_clean", "finetuned_base": str(ft) if ft else None,
                            "timm": cfg["models"]["deit_small"]["timm_name"]}
        else:
            tp = Path(spec.teacher)
            if not tp.is_file():
                raise MissingDependency(f"teacher checkpoint not found: {tp}")
            teacher_sha = sha256_file(tp)
            teacher_desc = {"kind": "checkpoint", "path": str(tp.resolve())}
            # A train_v2 ckpt_last.pt exists after epoch 1: refuse a teacher run
            # that has not finished (exit 3, re-deferred by run_queue) and a
            # smoke teacher for a non-smoke student.
            try:
                tck = _read_ckpt(tp)
            except Exception:  # legacy (July) checkpoint: no meta to check
                tck = None
            if tck is not None:
                tm = tck.get("meta") or {}
                t_ep, t_tot = tck.get("epoch"), tm.get("epochs_total")
                del tck
                if t_tot is not None and t_ep is not None and int(t_ep) < int(t_tot):
                    raise MissingDependency(f"teacher {tp} is an unfinished run (epoch {t_ep}/{t_tot})")
                if (tm.get("signature") or {}).get("smoke") and not spec.smoke:
                    raise ValueError(f"teacher {tp} is a --smoke run; refusing it for a non-smoke student")

    # ── data (the held-out sha is part of the signature) ─────────────────────
    data = build_train_data(
        cfg, legacy_perm_seed=hyper["legacy_perm_seed"], holdout_n=spec.holdout_n,
        data_seed=spec.data_seed,
        train_limit=int(rev["smoke"]["train_images"]) if spec.smoke else None,
        holdout_limit=int(rev["smoke"]["holdout"]) if spec.smoke else None,
    )
    sig = spec.signature(data.holdout_sha256, teacher_sha)

    # ── resume detection (done was handled above) ───────────────────────────
    resume_ck: Optional[dict] = None
    if ckpt_last.is_file():
        resume_ck = _read_ckpt(ckpt_last)
        old = (resume_ck.get("meta") or {}).get("signature") or {}
        for k in SIG_IGNORED_KEYS:
            if _sig_json(old.get(k)) != _sig_json(sig.get(k)):
                print(f"[train_v2] note: {k} {old.get(k)!r} -> {sig.get(k)!r} on resume: the "
                      "augmentation draws of the remaining epochs differ from an uninterrupted run")
        diff = _sig_diff(old, sig)
        if diff:
            raise ResumeMismatch(f"{ckpt_last} was written with different arguments (fields: {diff}); "
                                 "refusing to resume. Use --force-restart to start over.")

    # ── model: compress (load_model) BEFORE defend ───────────────────────────
    try:
        model = load_undefended_model(spec.dataset, spec.precision, cfg, dev_str)
    except FileNotFoundError as exc:
        raise MissingDependency(str(exc)) from exc
    n_blocks = r["num_trainable_blocks"]
    expected = expected_trainable(model, n_blocks)
    dq_report = None
    if r["dequantize_last_blocks"]:
        dq_report = dequantize_last_blocks(model, n_blocks=n_blocks, include_head=True)
        bad = dequant_freeze(model, n_blocks)
        if bad:
            print(f"\n*** WARNING: non-float parameters left frozen after dequantisation: {bad[:8]} ***\n")
    else:
        legacy_freeze(model, n_blocks)
    n_train = trainable_count(model)
    pc = count_params(model)
    print(f"[train_v2] trainable params: {n_train:,} / {pc['total']:,} logical "
          f"(last-{n_blocks}-blocks+head = {expected:,}; FP32 reference 7,482,856 Imagenette, "
          f"7,174,856 TinyImageNet)")
    if r["dequantize_last_blocks"] and n_train != expected:
        print(f"\n*** WARNING: trainable count {n_train:,} != expected {expected:,} "
              f"(dequantised {spec.precision}); check dequantize_last_blocks / head padding ***\n")
    if not r["dequantize_last_blocks"] and spec.precision != "fp32":
        print(f"[train_v2] NOTE: legacy freeze at {spec.precision}: only LayerNorm + biases of the last "
              f"{n_blocks} blocks and the head bias train ({n_train:,} params), as in July")
    nonfp32 = [n for n, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
    if nonfp32:
        print(f"\n*** WARNING: trainable non-fp32 parameters: {nonfp32[:8]} ***\n")

    teacher = None
    if spec.defense == "atkd":
        if teacher_desc["kind"] == "fp32_clean":
            teacher = load_undefended_model(spec.dataset, "fp32", cfg, dev_str)
        else:
            # precision="fp32": legacy checkpoints need it; slim ones are checked against meta.
            teacher, tinfo = load_defended_model(spec.teacher, cfg, dev_str, precision="fp32")
            tmeta = (tinfo or {}).get("meta") or {}
            teacher_desc["info"] = {
                "format": (tinfo or {}).get("format"), "epoch": (tinfo or {}).get("epoch"),
                **{k: tmeta.get(k) for k in ("dataset", "precision", "defense", "recipe_name",
                                             "train_seed", "run_name", "exp_id")}}
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    mean, std = list(cfg["dataset"]["mean"]), list(cfg["dataset"]["std"])
    adversary = Adversary(model, r, spec.eps, mean, std, device)
    restrict_idx = None
    if spec.dataset == "imagenette" and cfg["dataset"].get("label_mode") == "imagenet" \
            and rev.get("eval", {}).get("restrict10_also", False):
        from utils.metrics_v2 import imagenette_imagenet_indices

        restrict_idx = imagenette_imagenet_indices()

    # ── seeds, loaders, optimiser (no RNG is consumed before this point by training code) ──
    seed_everything(spec.train_seed)
    pin = True
    train_loader, loader_gen = make_train_loader(
        data.train_set, hyper["batch_size"], spec.num_workers, spec.legacy_rng, spec.train_seed, pin)
    steps_per_epoch = len(train_loader)
    hold_loader = None
    if data.holdout_set is not None:
        hg = torch.Generator()
        hg.manual_seed(int(spec.data_seed))
        hold_loader = DataLoader(data.holdout_set, batch_size=hyper["eval_batch_size"], shuffle=False,
                                 num_workers=spec.num_workers, pin_memory=pin, generator=hg)
    guard_loader = None
    if spec.legacy_rng:
        guard_loader = DataLoader(Subset(data.train_set, range(min(LEGACY_GUARD_N, len(data.train_set)))),
                                  batch_size=hyper["batch_size"], shuffle=False, num_workers=0,
                                  pin_memory=False)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=hyper["lr"], weight_decay=hyper["weight_decay"])
    W = hyper["warmup_epochs"]
    if r["warmup"] == "lr_div10":
        def _lam(e: int) -> float:
            return 0.1 if e < W else 1.0
        per_step = False
    else:
        total_w = max(1, W * steps_per_epoch)

        def _lam(s: int) -> float:
            return min(1.0, (s + 1) / total_w)
        per_step = True
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lam)

    git = git_info()
    meta_base = {
        "format_user": "train_v2",
        "dataset": spec.dataset, "precision": spec.precision,
        "defense": spec.defense, "recipe_name": spec.recipe_name, "recipe": r,
        "overrides": spec.overrides, "recipe_notes": spec.recipe_notes,
        "dequantize_last_blocks": r["dequantize_last_blocks"], "num_trainable_blocks": n_blocks,
        "train_seed": spec.train_seed, "data_seed": spec.data_seed, "eps": spec.eps,
        "holdout_n": spec.holdout_n, "holdout_sha256": data.holdout_sha256,
        "teacher": teacher_desc, "teacher_sha256": teacher_sha,
        "trainable_params": n_train, "expected_trainable": expected,
        "dequantize_report": dq_report, "adversary": adversary.describe(), "hyper": hyper,
        "legacy_rng": spec.legacy_rng, "num_workers": spec.num_workers, "git": git,
        "base_yaml_sha256": spec.base_yaml_sha256, "revision_yaml_sha256": spec.revision_yaml_sha256,
        "exp_id": spec.exp_id, "run_name": spec.run_name, "signature": sig,
    }

    # ── resume or fresh start ─────────────────────────────────────────────────
    start_epoch = 1
    prev_wall: Optional[float] = None
    baseline_clean: Optional[float] = None
    if resume_ck is not None:
        last_ep = int(resume_ck.get("epoch", 0))
        _restore(resume_ck, model, optimizer, scheduler, loader_gen)
        recs = read_epochs(epochs_path, max_epoch=last_ep)
        rec_last = (resume_ck.get("meta") or {}).get("last_epoch_record")
        if rec_last is not None and not any(int(x.get("epoch", -1)) == last_ep for x in recs):
            append_epoch(epochs_path, rec_last)  # crash between checkpoint and log line
            recs.append(rec_last)
        for x in recs:
            if int(x.get("epoch", -1)) == 0 and x.get("heldout"):
                baseline_clean = x["heldout"].get("clean_acc")
        if baseline_clean is None and recs:
            baseline_clean = recs[0].get("legacy_guard_clean_acc") if spec.legacy_rng else None
        prev_wall = (rec_last or {}).get("wall_s")
        start_epoch = last_ep + 1
        print(f"[train_v2] resuming after epoch {last_ep}/{E} from {ckpt_last}")
    else:
        if epochs_path.exists():
            epochs_path.unlink()  # no checkpoint -> any old lines are stale
        rec0: dict = {"epoch": 0, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "trainable_params": n_train}
        rec0["sanity_linf"] = _sanity_check(spec, model, adversary, train_loader, data, hyper, device)
        if spec.legacy_rng and LEGACY_RNG_RECIPES[spec.recipe_name]["baseline_guard"]:
            rec0["legacy_guard_clean_acc"] = legacy_guard_clean_acc(model, guard_loader, device)
            baseline_clean = rec0["legacy_guard_clean_acc"]
        if hold_loader is not None:
            rec0["heldout"] = evaluate_holdout(
                model, hold_loader, eps=spec.eps, pgd_steps=hyper["holdout_pgd_steps"],
                pgd_alpha=hyper["holdout_pgd_alpha"], mean=mean, std=std,
                attack_seed_base=hyper["attack_seed"], device=device, restrict_idx=restrict_idx,
                desc="holdout e0")
            baseline_clean = rec0["heldout"]["clean_acc"]
            print(f"[train_v2] epoch 0 held-out: clean={rec0['heldout']['clean_acc']:.4f} "
                  f"fgsm={rec0['heldout']['fgsm_acc']:.4f} pgd={rec0['heldout']['pgd_acc']:.4f} "
                  f"(n={rec0['heldout']['n']})")
        append_epoch(epochs_path, rec0)

    # ── epochs ────────────────────────────────────────────────────────────────
    deadline = os.environ.get("ADVC_DEADLINE_UNIX")
    deadline_t = float(deadline) if deadline else None
    alpha_kd = hyper.get("kd_alpha")
    tau = hyper.get("kd_tau")
    last_rec: Optional[dict] = None
    for epoch in range(start_epoch, E + 1):
        if deadline_t is not None and prev_wall is not None and time.time() + prev_wall > deadline_t:
            print(f"[train_v2] deadline: epoch {epoch} needs ~{prev_wall:.0f}s, "
                  f"{deadline_t - time.time():.0f}s left; state saved after epoch {epoch - 1}. Exit 4.")
            return EXIT_DEADLINE
        t_ep = time.time()
        model.train()
        if teacher is not None:
            teacher.eval()
        lr_start = optimizer.param_groups[0]["lr"]
        sums = {"loss": 0.0, "ce_clean": 0.0, "ce_adv": 0.0, "kl": 0.0}
        n_all = n_c = n_a = corr_all = corr_adv = corr_clean = 0
        linf_max = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{E}", leave=True, dynamic_ncols=True)
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            B = images.size(0)
            n_clean = int(round(B * r["clean_mix"]))
            parts = []
            if n_clean > 0:
                parts.append(images[:n_clean])
            if n_clean < B:
                adv = adversary(images[n_clean:], labels[n_clean:])
                linf_max = max(linf_max, pixel_linf(adv, images[n_clean:], adversary.mean_t, adversary.std_t))
                parts.append(adv)
            x_mix = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            model.train()

            z_t = None
            if teacher is not None:
                with torch.no_grad():
                    z_t = logits_of(teacher, x_mix).to(device)
            optimizer.zero_grad()
            z = logits_of(model, x_mix)
            loss, comps = at_loss(z, labels, n_clean, r["loss"])
            kl_val = None
            if teacher is not None:
                kl = kd_kl(z, z_t, tau, r["kd_direction"]) * (tau ** 2)
                loss = alpha_kd * loss + (1.0 - alpha_kd) * kl
                kl_val = float(kl.detach().item())
            loss.backward()
            optimizer.step()
            if per_step:
                scheduler.step()

            sums["loss"] += float(loss.detach().item()) * B
            if comps["ce_clean"] is not None:
                sums["ce_clean"] += comps["ce_clean"] * n_clean
            if comps["ce_adv"] is not None:
                sums["ce_adv"] += comps["ce_adv"] * (B - n_clean)
            if kl_val is not None:
                sums["kl"] += kl_val * B
            pred = z.detach().argmax(1)
            hit = pred == labels
            corr_all += int(hit.sum().item())
            corr_clean += int(hit[:n_clean].sum().item())
            corr_adv += int(hit[n_clean:].sum().item())
            n_all += B
            n_c += n_clean
            n_a += B - n_clean
            loop.set_postfix(loss=f"{sums['loss'] / n_all:.4f}", acc=f"{corr_all / n_all:.4f}")
            hb({"epoch": epoch, "of": E, "images": n_all})
        if not per_step:
            scheduler.step()

        rec: dict = {
            "epoch": epoch, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "lr_start": lr_start, "lr_end": optimizer.param_groups[0]["lr"],
            "steps": steps_per_epoch, "n_train": n_all, "n_clean": n_c, "n_adv": n_a,
            "loss": sums["loss"] / max(1, n_all),
            "ce_clean": sums["ce_clean"] / n_c if n_c else None,
            "ce_adv": sums["ce_adv"] / n_a if n_a else None,
            "kl": sums["kl"] / n_all if teacher is not None and n_all else None,
            "train_acc_mixed": corr_all / max(1, n_all),
            "train_acc_clean": corr_clean / n_c if n_c else None,
            "train_acc_adv": corr_adv / n_a if n_a else None,
            "train_adv_linf_max": linf_max,
            "train_wall_s": round(time.time() - t_ep, 2),
        }
        if spec.legacy_rng:
            # July order: training, scheduler.step(), guard measurement, checkpoint.
            # bac7982 had no baseline (hard-coded 0.0): without a held-out slice
            # july_imagenette therefore logs the guard value but computes no drop.
            rec["legacy_guard_clean_acc"] = legacy_guard_clean_acc(model, guard_loader, device)
        flags: list[str] = []
        if hold_loader is not None and (spec.eval_every_epoch or epoch == E):
            ho = evaluate_holdout(
                model, hold_loader, eps=spec.eps, pgd_steps=hyper["holdout_pgd_steps"],
                pgd_alpha=hyper["holdout_pgd_alpha"], mean=mean, std=std,
                attack_seed_base=hyper["attack_seed"], device=device, restrict_idx=restrict_idx,
                desc=f"holdout e{epoch}")
            rec["heldout"] = ho
            print(f"[train_v2] epoch {epoch} held-out: clean={ho['clean_acc']:.4f} "
                  f"fgsm={ho['fgsm_acc']:.4f} pgd={ho['pgd_acc']:.4f}")
            cur_clean = ho["clean_acc"]
            if ho["pgd_acc"] is not None and ho["pgd_acc"] <= PGD_ZERO_FLAG:
                flags.append("pgd_near_zero")
                print(f"\n*** WARNING: held-out PGD-{ho['pgd_steps']} acc = {ho['pgd_acc']:.4f} after "
                      f"epoch {epoch} (catastrophic-overfitting signature if FGSM acc is high: "
                      f"fgsm={ho['fgsm_acc']:.4f}) ***\n")
        else:
            cur_clean = rec.get("legacy_guard_clean_acc")
        if baseline_clean is not None and cur_clean is not None:
            drop = baseline_clean - cur_clean
            rec["clean_drop_vs_baseline"] = drop
            if drop > CLEAN_DROP_WARN:
                flags.append("clean_drop_gt_0.15")
                print(f"\n*** WARNING: clean_acc dropped {drop:.4f} (> {CLEAN_DROP_WARN}) after epoch "
                      f"{epoch} (baseline {baseline_clean:.4f} -> {cur_clean:.4f}). Continuing. ***\n")
        rec["flags"] = flags

        # checkpoint (record inside meta, so a crash before the log line is recoverable)
        rec["wall_s"] = round(time.time() - t_ep, 2)
        meta = dict(meta_base, last_epoch_record=rec, epochs_total=E,
                    loader_generator_state_b64=(base64.b64encode(
                        loader_gen.get_state().numpy().tobytes()).decode("ascii")
                        if loader_gen is not None else None))
        ep_path = run_dir / f"ckpt_epoch{epoch}.pt"
        # save_slim_checkpoint is atomic (tmp + os.replace): ckpt_last.pt is never partial.
        _save(ckpt_last, model, meta, epoch, optimizer=optimizer, scheduler=scheduler, rng=True)
        if spec.keep_all_epochs or epoch == E:
            _atomic_copy(ckpt_last, ep_path)
        if not spec.keep_all_epochs:
            prev = run_dir / f"ckpt_epoch{epoch - 1}.pt"
            if prev.is_file():
                prev.unlink()
        rec["wall_s"] = round(time.time() - t_ep, 2)
        append_epoch(epochs_path, rec)
        prev_wall = rec["wall_s"]
        last_rec = rec
        print(f"[train_v2] epoch {epoch}/{E}: loss={rec['loss']:.4f} train_acc={rec['train_acc_mixed']:.4f} "
              f"adv_linf_max={linf_max:.5f} wall={rec['wall_s']:.0f}s")

    # ── completion ───────────────────────────────────────────────────────────
    final_ep = run_dir / f"ckpt_epoch{E}.pt"
    if not final_ep.is_file() and ckpt_last.is_file():
        _atomic_copy(ckpt_last, final_ep)  # crash between the last save and its copy
    recs = read_epochs(epochs_path)
    if last_rec is None and recs:
        last_rec = recs[-1]
    final_ho = (last_rec or {}).get("heldout")
    metrics = {
        "status": "done",
        "signature": sig,
        "config": {k: v for k, v in meta_base.items() if k not in ("signature",)},
        "env": results_io.env_info(),
        "git": git,
        "started_utc": started_utc,
        "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s_this_process": round(time.time() - t_start, 2),
        "train_wall_s_total": round(sum(float(x.get("wall_s", 0.0)) for x in recs if x.get("epoch", 0) > 0), 2),
        "epochs": E,
        "final_heldout": final_ho,
        "final_train": {k: (last_rec or {}).get(k) for k in
                        ("loss", "ce_clean", "ce_adv", "kl", "train_acc_mixed", "train_acc_adv",
                         "legacy_guard_clean_acc", "flags")},
        "trainable_params": n_train,
        "expected_trainable": expected,
        "checkpoint": str((run_dir / f"ckpt_epoch{E}.pt").resolve()),
        "checkpoint_last": str(ckpt_last.resolve()),
        "epochs_log": str(epochs_path.resolve()),
        "bnb_log_warnings": warn_counts,
    }
    results_io.write_metrics(run_dir, metrics)  # also archives a stale failed.json
    print(f"[train_v2] done -> {metrics_path}")
    print("ADVC_STATUS: done", flush=True)
    return EXIT_OK


def _restore(ck: dict, model: nn.Module, optimizer, scheduler, loader_gen: Optional[torch.Generator]) -> None:
    """Restore trainable params (advc_slim_v1 "trainable"), optimizer, scheduler,
    RNG states (utils.model_io.restore_rng_state) and the loader generator.

    Must run AFTER the same freeze/dequantisation as the original run (the
    parameter names and the optimizer's parameter order then match)."""
    from utils.model_io import restore_rng_state

    load_trainable_state_dict(model, ck["trainable"], strict=True)
    if ck.get("optimizer") is not None:
        optimizer.load_state_dict(ck["optimizer"])
    if ck.get("scheduler") is not None:
        scheduler.load_state_dict(ck["scheduler"])
    restore_rng_state(ck.get("rng"))
    b64 = (ck.get("meta") or {}).get("loader_generator_state_b64")
    if loader_gen is not None and b64:
        import numpy as np

        st = torch.from_numpy(np.frombuffer(base64.b64decode(b64), dtype=np.uint8).copy())
        loader_gen.set_state(st)


def _sanity_check(spec: RunSpec, model: nn.Module, adversary: Adversary, train_loader: DataLoader,
                  data: TrainData, hyper: dict, device: torch.device) -> float:
    """Pre-training perturbation check; returns the measured pixel L-inf.

    july_*: exactly July _check_fgsm_perturbation: next(iter(train_loader)) (this
    consumes the global RNG as July did), plain torchattacks FGSM at eps, L-inf
    must lie in eps*(1 +- 10 %). Other recipes: one batch of the configured
    adversary on the first training images, inside fork_rng (no RNG consumed);
    projected adversaries must satisfy L-inf <= eps.
    """
    eps = spec.eps
    if spec.legacy_rng:
        import torchattacks

        fg = torchattacks.FGSM(_LogitsWrapper(model), eps=eps)
        fg.set_normalization_used(mean=adversary.mean, std=adversary.std)
        images, labels = next(iter(train_loader))
        images, labels = images.to(device), labels.to(device)
        linf = pixel_linf(fg(images, labels), images, adversary.mean_t, adversary.std_t)
        lo, hi = eps * (1 - LEGACY_CHECK_TOL), eps * (1 + LEGACY_CHECK_TOL)
        print(f"[train_v2] July FGSM perturbation check: L-inf={linf:.5f} expected [{lo:.5f}, {hi:.5f}]")
        if not lo <= linf <= hi:
            raise ValueError(f"FGSM perturbation sanity check FAILED: L-inf {linf:.5f} not in [{lo:.5f}, {hi:.5f}]")
        return linf
    with _fork_rng(device):
        n = min(hyper["batch_size"], len(data.train_set))
        dl = DataLoader(Subset(data.train_set, range(n)), batch_size=n, shuffle=False, num_workers=0)
        images, labels = next(iter(dl))
        images, labels = images.to(device), labels.to(device)
        adv = adversary(images, labels)
        model.train()
        linf = pixel_linf(adv, images, adversary.mean_t, adversary.std_t)
    projected = adversary.kind == "pgd" or adversary.project
    bound = eps + PROJECT_CHECK_TOL if projected else adversary.step + (eps if adversary.random_start else 0.0) + PROJECT_CHECK_TOL
    print(f"[train_v2] adversary check ({adversary.describe()['impl']}): L-inf={linf:.5f} (bound {bound:.5f})")
    if linf > bound or linf <= 0.0:
        raise ValueError(f"adversary sanity check FAILED: L-inf {linf:.5f}, bound {bound:.5f}")
    return linf
