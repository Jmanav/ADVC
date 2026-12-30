"""
tests/test_metrics_v2.py

utils/metrics_v2.compute_metrics on hand-made examples, and the Wilson
interval it re-exports from utils/runlog.py. Pure numpy, CPU only.

    python -m pytest tests/test_metrics_v2.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.metrics_v2 import compute_metrics, wilson_interval  # noqa: E402

# 10 images, labels 0..9.
#   images 0-2: clean correct, adv correct        (robust)
#   images 3-6: clean correct, adv wrong          (flipped: 4)
#   image  7  : clean wrong,   adv correct        (attack "fixes" it)
#   images 8-9: clean wrong,   adv wrong
LABELS = list(range(10))
CLEAN = [0, 1, 2, 3, 4, 5, 6, 0, 0, 0]
ADV = [0, 1, 2, 9, 9, 9, 9, 7, 1, 1]


def test_hand_example_exact() -> None:
    m = compute_metrics(LABELS, CLEAN, ADV)
    assert m["n"] == 10
    assert m["n_clean_correct"] == 7
    assert m["n_initially_correct"] == 7
    assert m["n_robust_correct"] == 4          # images 0, 1, 2, 7
    assert m["n_flipped"] == 4
    assert m["clean_acc"] == pytest.approx(0.7, abs=1e-12)
    assert m["robust_acc"] == pytest.approx(0.4, abs=1e-12)
    assert m["asr_all"] == pytest.approx(0.6, abs=1e-12)
    assert m["asr_on_correct"] == pytest.approx(4 / 7, abs=1e-12)
    assert m["gap"] == pytest.approx(0.3, abs=1e-12)
    # Internal consistency: one image set for every number.
    assert m["gap"] == pytest.approx(m["clean_acc"] - m["robust_acc"], abs=1e-15)
    assert m["asr_all"] == pytest.approx(1.0 - m["robust_acc"], abs=1e-15)


def test_asr_on_correct_differs_from_asr_all() -> None:
    """asr_on_correct ignores images the model already got wrong."""
    m = compute_metrics(LABELS, CLEAN, ADV)
    assert m["asr_on_correct"] != pytest.approx(m["asr_all"])


def test_clean_only() -> None:
    m = compute_metrics(LABELS, CLEAN)
    assert set(m) == {"n", "n_clean_correct", "clean_acc"}
    assert m["clean_acc"] == pytest.approx(0.7)


def test_asr_on_correct_none_when_nothing_correct() -> None:
    y = [1, 2, 3]
    m = compute_metrics(y, [0, 0, 0], [1, 0, 0])
    assert m["n_initially_correct"] == 0
    assert m["n_flipped"] == 0
    assert m["asr_on_correct"] is None
    assert m["clean_acc"] == 0.0
    assert m["robust_acc"] == pytest.approx(1 / 3)
    assert m["gap"] == pytest.approx(-1 / 3)       # negative gap is allowed


def test_empty_set_gives_none_rates() -> None:
    m = compute_metrics([], [], [])
    assert m["n"] == 0
    for k in ("clean_acc", "robust_acc", "asr_all", "gap", "asr_on_correct"):
        assert m[k] is None, k


def test_perfectly_robust_and_fully_broken() -> None:
    y = [3, 4, 5, 6]
    robust = compute_metrics(y, y, y)
    assert robust["asr_all"] == 0.0 and robust["asr_on_correct"] == 0.0 and robust["gap"] == 0.0
    broken = compute_metrics(y, y, [0, 0, 0, 0])
    assert broken["asr_all"] == 1.0 and broken["asr_on_correct"] == 1.0 and broken["gap"] == 1.0


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        compute_metrics([0, 1], [0])
    with pytest.raises(ValueError):
        compute_metrics([0, 1], [0, 1], [0])


def test_torch_and_numpy_inputs_agree() -> None:
    torch = pytest.importorskip("torch")
    ref = compute_metrics(LABELS, CLEAN, ADV)
    via_np = compute_metrics(np.array(LABELS), np.array(CLEAN), np.array(ADV))
    via_t = compute_metrics(torch.tensor(LABELS), torch.tensor(CLEAN), torch.tensor(ADV))
    assert ref == via_np == via_t


def test_imagenet_index_labels() -> None:
    """Labels in ImageNet index space (Imagenette): only equality matters."""
    y = [0, 217, 701, 574]
    m = compute_metrics(y, [0, 217, 5, 574], [0, 999, 5, 574])
    assert m["clean_acc"] == pytest.approx(0.75)
    assert m["robust_acc"] == pytest.approx(0.5)
    assert m["asr_on_correct"] == pytest.approx(1 / 3)


# ── Wilson interval ───────────────────────────────────────────────────────────

def test_wilson_sanity() -> None:
    lo, hi = wilson_interval(7, 10)
    assert 0.0 <= lo < 0.7 < hi <= 1.0
    assert lo == pytest.approx(0.39677, abs=1e-4)
    assert hi == pytest.approx(0.89222, abs=1e-4)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) == (None, None)
    # Narrower with more data at the same proportion.
    lo2, hi2 = wilson_interval(700, 1000)
    assert hi2 - lo2 < hi - lo
    # Symmetric around 1/2: CI(k) mirrors CI(n - k).
    a, b = wilson_interval(3, 10)
    c, d = wilson_interval(7, 10)
    assert a == pytest.approx(1 - d) and b == pytest.approx(1 - c)
