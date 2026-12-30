"""
utils/seeding.py

Seeding and evaluation-determinism helpers for the C-01 harness (run.py).

Why this exists: before C-01 the evaluation scripts seeded only the subset
generator (experiments/eval_phase1.py:109-112); PGD random start and patch
placement used the unseeded global RNG (REVISION_PLAN.md §1.4). Every harness
attack call is now preceded by torch.manual_seed(attack_seed(seed, batch_idx)).
"""

from __future__ import annotations

import os
import random


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy (if installed) and torch (CPU + all CUDA devices).

    Args:
        seed: Integer seed.
    """
    seed = int(seed)
    random.seed(seed)
    # Only affects subprocesses started after this point (hash randomisation of
    # the current interpreter is fixed at start-up); recorded for completeness.
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)  # also seeds every CUDA device's generator
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_eval_determinism(tf32: bool) -> dict:
    """Configure cuDNN / TF32 flags for evaluation and return the applied state.

    - cudnn.deterministic = False, cudnn.benchmark = False (the PyTorch defaults,
      which the July phase scripts also ran with). DeiT-S has one Conv2d, the
      patch embedding. On a T4 (torch 2.11 / cu130) deterministic=True selects a
      backward-to-input algorithm that is ~500x slower at batch 24 and 32 only
      (RESULTS_LOG R-004: 16.5 vs ~8000 img/s), making every attack step ~10x
      slower; decided 2026-11-13 to use deterministic=False. benchmark stays
      False: with it on, a repeated bs32 gradient was not bit-identical (R-004 C),
      whereas deterministic=False / benchmark=False gave bit-identical repeats in
      one process. Cross-session repeatability is checked by repro_check.
    - TF32 is set EXPLICITLY for both cuBLAS matmuls and cuDNN convolutions, so
      the run log records exactly what was used instead of relying on PyTorch's
      version-dependent defaults.

    We deliberately do NOT call torch.use_deterministic_algorithms(True): the
    bitsandbytes INT8 (Linear8bitLt) / NF4 (Linear4bit) kernels are custom CUDA
    ops that may have no deterministic implementation registered, in which case
    PyTorch raises at the first INT8/INT4 forward. Determinism of the quantised
    paths is instead checked empirically (C-01 "done when": the same cell run
    twice yields identical JSON).

    Args:
        tf32: Allow TF32 tensor-core math for fp32 matmuls and convolutions.

    Returns:
        Dict of the flags as now set (for the run log).
    """
    import torch

    torch.backends.cudnn.deterministic = False  # R-004; see docstring
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    return {
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "use_deterministic_algorithms": False,
    }


def attack_seed(base: int, batch_idx: int) -> int:
    """Seed used immediately before the attack call on batch `batch_idx`.

    Kept identical to the Q4 sweep (`torch.manual_seed(seed + b)`,
    scratchpad/checks/pgd_epoch_sweep.py:92-94) so harness numbers are
    comparable with the A-13 sweep. Note this means (seed=0, batch=1) and
    (seed=1, batch=0) share a stream; multi-seed analyses should therefore use
    seeds that differ by more than the number of batches (e.g. 0, 1000, 2000).

    Args:
        base: Run-level seed.
        batch_idx: 0-based batch index within the evaluation loader.

    Returns:
        Integer seed.
    """
    return int(base) + int(batch_idx)


def per_batch_seed(attack_seed: int, batch_idx: int) -> int:
    """Collision-free per-batch seed for the revision scripts (scripts/evaluate.py).

    int(sha256(f"{attack_seed}:{batch_idx}")) mod 2**31. Unlike attack_seed()
    above (base + b, kept for run.py / Q4-sweep comparability), different
    (attack_seed, batch) pairs do not share a stream (docs/AUDIT.md §4.10).

    Args:
        attack_seed: Run-level attack seed (configs/revision.yaml seeds.attack_seed).
        batch_idx: 0-based batch index in the evaluation order.

    Returns:
        Integer in [0, 2**31).
    """
    import hashlib

    digest = hashlib.sha256(f"{int(attack_seed)}:{int(batch_idx)}".encode("ascii")).hexdigest()
    return int(digest, 16) % (2 ** 31)
