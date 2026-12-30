"""
utils/metrics_v2.py

Per-image metrics for the revision scripts (pure numpy; CPU-testable).

Every number in one compute_metrics() result comes from the SAME image set,
so clean_acc - robust_acc == gap always holds (fixes docs/AUDIT.md §4.9 / B4
for new results). utils/metrics.py is unchanged and still serves the legacy
phase scripts.

Definitions:
    clean_acc      = mean(clean_pred == y)
    robust_acc     = mean(adv_pred == y)
    asr_all        = 1 - robust_acc  (all images misclassified under attack;
                     the paper's ASR, = utils/metrics.attack_success_rate)
    asr_on_correct = #(clean correct and adv wrong) / #(clean correct)
    gap            = clean_acc - robust_acc
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from utils.runlog import wilson_interval  # noqa: F401 — re-exported (single implementation)


def _as_np(x: Any) -> np.ndarray:
    """Convert a list / numpy array / (CPU or CUDA) torch tensor to numpy."""
    if hasattr(x, "detach"):  # torch tensor, without importing torch here
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def compute_metrics(
    labels: Sequence[int] | np.ndarray,
    clean_pred: Sequence[int] | np.ndarray,
    adv_pred: Sequence[int] | np.ndarray | None = None,
) -> dict:
    """Accuracy / ASR / gap from per-image predictions on one image set.

    Args:
        labels: (N,) ground-truth labels (same index space as the predictions;
            ImageNet indices for Imagenette).
        clean_pred: (N,) predictions on the clean images.
        adv_pred: (N,) predictions on the attacked images, or None.

    Returns:
        {"n", "n_clean_correct", "clean_acc"} and, with adv_pred,
        {"n_robust_correct", "robust_acc", "asr_all", "n_initially_correct",
         "n_flipped", "asr_on_correct", "gap"}. Rates are None when n == 0;
        asr_on_correct is None when n_initially_correct == 0.

    Raises:
        ValueError: arrays of different lengths.
    """
    y = _as_np(labels).reshape(-1).astype(np.int64)
    c = _as_np(clean_pred).reshape(-1).astype(np.int64)
    if c.shape != y.shape:
        raise ValueError(f"clean_pred has {c.size} entries, labels {y.size}")
    n = int(y.size)
    clean_ok = c == y
    n_clean = int(clean_ok.sum())
    clean_acc = n_clean / n if n else None
    out: dict = {"n": n, "n_clean_correct": n_clean, "clean_acc": clean_acc}
    if adv_pred is None:
        return out

    a = _as_np(adv_pred).reshape(-1).astype(np.int64)
    if a.shape != y.shape:
        raise ValueError(f"adv_pred has {a.size} entries, labels {y.size}")
    adv_ok = a == y
    n_rob = int(adv_ok.sum())
    robust_acc = n_rob / n if n else None
    n_flipped = int((clean_ok & ~adv_ok).sum())
    out.update({
        "n_robust_correct": n_rob,
        "robust_acc": robust_acc,
        "asr_all": (1.0 - robust_acc) if n else None,
        "n_initially_correct": n_clean,
        "n_flipped": n_flipped,
        "asr_on_correct": (n_flipped / n_clean) if n_clean else None,
        "gap": (clean_acc - robust_acc) if n else None,
    })
    return out


def restrict_argmax(logits: Any, class_indices: Sequence[int]) -> np.ndarray:
    """Argmax over only the given columns, returned in the ORIGINAL index space.

    E.g. Imagenette "restricted-10" predictions: restrict_argmax(logits_1000,
    imagenette_imagenet_indices()) gives ImageNet indices comparable with the
    remapped labels. Ties go to the first index in `class_indices` order.

    Args:
        logits: (N, C) array / tensor.
        class_indices: K distinct column indices into C.

    Returns:
        (N,) int64 array of chosen indices (each one of class_indices).
    """
    z = _as_np(logits)
    if z.ndim != 2:
        raise ValueError(f"logits must be 2-D (N, C), got shape {z.shape}")
    idx = np.asarray(class_indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        raise ValueError("class_indices is empty")
    if idx.min() < 0 or idx.max() >= z.shape[1]:
        raise ValueError(f"class_indices out of range for {z.shape[1]} logits")
    return idx[np.argmax(z[:, idx], axis=1)]


def imagenette_imagenet_indices() -> list[int]:
    """The 10 Imagenette ImageNet-1k indices in ImageFolder folder order
    (sorted synset names), read from utils/datasets.py's table.

    utils.datasets is imported lazily (it pulls in torchvision / timm), so the
    rest of this module stays numpy-only.
    """
    from utils.datasets import _IMAGENETTE_TO_IMAGENET

    return [int(_IMAGENETTE_TO_IMAGENET[s]) for s in sorted(_IMAGENETTE_TO_IMAGENET)]
