"""
tests/test_remap.py

Imagenette folder -> ImageNet-1k index remap (utils/datasets.py) and the
"restricted-10" prediction rule (utils/metrics_v2.py). CPU only, no dataset.

Expected table (ImageNet-1k ILSVRC2012 class order):
    n01440764 -> 0   tench            n03394916 -> 566 French horn
    n02102040 -> 217 English springer n03417042 -> 569 garbage truck
    n02979186 -> 482 cassette player  n03425413 -> 571 gas pump
    n03000684 -> 491 chain saw        n03445777 -> 574 golf ball
    n03028079 -> 497 church           n03888257 -> 701 parachute
(Parachute is n03888257. n03888605 is "parallel bars", ImageNet index 702,
and is not an Imagenette class.)

    python -m pytest tests/test_remap.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("timm")          # utils.datasets -> models.loader imports timm
pytest.importorskip("yaml")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.datasets import _IMAGENETTE_TO_IMAGENET, remap_subset_labels  # noqa: E402
from utils.metrics_v2 import imagenette_imagenet_indices, restrict_argmax  # noqa: E402

EXPECTED = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "english springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "french horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}
SORTED_INDICES = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]

_CFG = {"dataset": {"name": "imagenette", "label_mode": "imagenet"}}


def test_table_matches_expected() -> None:
    assert {k: v[0] for k, v in EXPECTED.items()} == dict(_IMAGENETTE_TO_IMAGENET)


def test_table_matches_timm_imagenet_order() -> None:
    """Cross-check against timm's canonical ImageNet-1k ordering (the order the
    pretrained DeiT-S head uses) and its class descriptions."""
    try:
        from timm.data.imagenet_info import ImageNetInfo   # as utils/datasets.py imports it
    except ImportError:
        pytest.skip("timm.data.ImageNetInfo not available in this timm version")
    info = ImageNetInfo()
    for synset, (idx, name) in EXPECTED.items():
        assert info.index_to_label_name(idx) == synset, (idx, synset)
        desc = getattr(info, "index_to_description", None)
        if desc is not None:
            assert name in desc(idx).lower(), (idx, desc(idx))


def _fake_folder(classes: list[str], per_class: int = 2) -> SimpleNamespace:
    """ImageFolder-like object: sorted .classes, .samples (path, idx), .targets."""
    samples = [(f"/fake/{c}/{j}.JPEG", i) for i, c in enumerate(classes) for j in range(per_class)]
    return SimpleNamespace(classes=list(classes), samples=list(samples),
                           targets=[t for _, t in samples])


def test_remap_subset_labels_imagenette() -> None:
    classes = sorted(EXPECTED)                  # ImageFolder sorts folder names
    ds = _fake_folder(classes)
    out = remap_subset_labels(ds, _CFG)
    assert out is ds
    for (path, lbl), t in zip(out.samples, out.targets):
        synset = path.split("/")[2]
        assert lbl == EXPECTED[synset][0] == t
    assert sorted(set(out.targets)) == SORTED_INDICES
    assert len(out.samples) == 20


def test_remap_unknown_synset_keeps_folder_label() -> None:
    classes = sorted(["n01440764", "n99999999"])
    ds = remap_subset_labels(_fake_folder(classes, per_class=1), _CFG)
    assert ds.targets == [0, 1]        # n01440764 -> 0 (tench); unknown keeps folder index 1


def test_remap_raw_label_mode_is_noop() -> None:
    classes = sorted(EXPECTED)
    ds = _fake_folder(classes)
    before = list(ds.targets)
    cfg = {"dataset": {"name": "imagenette", "label_mode": "raw"}}
    assert remap_subset_labels(ds, cfg).targets == before == [i for i in range(10) for _ in range(2)]


def test_imagenette_imagenet_indices_order() -> None:
    idx = imagenette_imagenet_indices()
    assert idx == SORTED_INDICES
    # Folder order: position k is the ImageNet index of the k-th sorted synset.
    assert idx == [EXPECTED[s][0] for s in sorted(EXPECTED)]


def test_restrict_argmax_hand_example() -> None:
    idx = imagenette_imagenet_indices()
    z = np.zeros((3, 1000), dtype=np.float32)
    # Row 0: a non-Imagenette class (5) wins the 1000-way argmax; among the 10
    # Imagenette logits 217 (English springer) is largest.
    z[0, 5], z[0, 217], z[0, 701] = 100.0, 3.0, 2.0
    # Row 1: parachute is the largest Imagenette logit, all others negative.
    z[1] = -1.0
    z[1, 701], z[1, 0] = 0.5, 0.25
    # Row 2: all ten Imagenette logits tie -> first index in class_indices order.
    z[2, 999] = 9.0
    pred = restrict_argmax(z, idx)
    assert pred.dtype == np.int64
    assert pred.tolist() == [217, 701, 0]
    assert np.argmax(z, axis=1).tolist() == [5, 701, 999]   # 1000-way rule differs
    assert set(pred.tolist()) <= set(idx)


def test_restrict_argmax_random_only_returns_given_indices() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(64, 1000))
    idx = imagenette_imagenet_indices()
    pred = restrict_argmax(z, idx)
    assert set(pred.tolist()) <= set(idx)
    ref = np.array(idx)[np.argmax(z[:, idx], axis=1)]
    assert np.array_equal(pred, ref)


def test_restrict_argmax_torch_input_and_errors() -> None:
    torch = pytest.importorskip("torch")
    z = torch.zeros(2, 1000)
    z[0, 482] = 1.0
    z[1, 574] = 1.0
    assert restrict_argmax(z, imagenette_imagenet_indices()).tolist() == [482, 574]
    with pytest.raises(ValueError):
        restrict_argmax(np.zeros(1000), [0, 1])           # not 2-D
    with pytest.raises(ValueError):
        restrict_argmax(np.zeros((2, 10)), [])            # empty
    with pytest.raises(ValueError):
        restrict_argmax(np.zeros((2, 10)), [3, 10])       # out of range
