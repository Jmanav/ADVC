"""
tests/test_trainable_count.py

Trainable-parameter counts of the defense trainer (defenses/train_v2.py), using
its REAL selection functions (dequant_freeze, legacy_freeze, expected_trainable,
trainable_count) and the real recipes from configs/revision.yaml.

Expected numbers (DeiT-S: dim 384, MLP 1536, 12 blocks):
  one block   = qkv 384*1152+1152 + proj 384*384+384 + fc1 384*1536+1536
                + fc2 1536*384+384 + norm1/norm2 4*384            = 1,774,464
  head 1000   = 384*1000+1000 = 385,000;   head 200 = 384*200+200 = 77,000
  paper (last 4 blocks + head, final `norm` frozen):
      1000-way: 4*1,774,464 + 385,000 = 7,482,856
       200-way: 4*1,774,464 +  77,000 = 7,174,856
  legacy July selection at INT8/INT4 (integer weights are skipped by the
  float-dtype filter; only LayerNorm affine terms + Linear biases train):
      per block  = biases 1152+384+1536+384 + LN 4*384 = 4,992; x4 = 19,968
      INT4      : + head bias 1000 / 200          -> 20,968 / 20,168
      INT8      : the loader pads the head to a multiple of 16 output rows for
                  cuBLASLt (1000 -> 1008, 200 -> 208, models/loader.py
                  pad_linear_out_features), so the STORED bias has 1008 / 208
                  elements: trainable_count (p.numel()) = 20,976 / 20,176, while
                  count_params()["trainable"] (logical, padding excluded) =
                  20,968 / 20,168.

CPU tests: FP32 timm model with pretrained=False (no download).
CUDA tests (skipped without CUDA + bitsandbytes): load_model at int8/int4 with
timm.create_model forced to pretrained=False (weights are random; counts do
not depend on them).

    python -m pytest tests/test_trainable_count.py -q
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
yaml = pytest.importorskip("yaml")
pytest.importorskip("torchvision")
pytest.importorskip("tqdm")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from defenses.train_v2 import (  # noqa: E402
    dequant_freeze,
    expected_trainable,
    legacy_freeze,
    resolve_recipe,
    trainable_count,
)
from models.loader import count_params, dequantize_last_blocks, load_config, load_model  # noqa: E402

TIMM_NAME = "deit_small_patch16_224"
PAPER = {1000: 7_482_856, 200: 7_174_856}
LEGACY_LOGICAL = {1000: 20_968, 200: 20_168}
LEGACY_STORED = {("int8", 1000): 20_976, ("int8", 200): 20_176,
                 ("int4", 1000): 20_968, ("int4", 200): 20_168}


def _rev() -> dict:
    return yaml.safe_load((_ROOT / "configs" / "revision.yaml").read_text(encoding="utf-8"))


def _recipe(name: str) -> dict:
    r, _, _ = resolve_recipe(_rev(), name, {})
    return r


def _trainable_names(model: torch.nn.Module) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def _only_last_blocks_and_head(names: list[str], first_block: int = 8) -> bool:
    for n in names:
        parts = n.split(".")
        if parts[0] == "head":
            continue
        if parts[0] == "blocks" and int(parts[1]) >= first_block:
            continue
        return False
    return True


# ── recipes ───────────────────────────────────────────────────────────────────

def test_recipes_selection_flags() -> None:
    paper = _recipe("paper")
    assert paper["dequantize_last_blocks"] is True
    assert paper["num_trainable_blocks"] == 4
    for name in ("july_imagenette", "july_tiny"):
        r = _recipe(name)
        assert r["dequantize_last_blocks"] is False
        assert r["num_trainable_blocks"] == 4


# ── FP32, CPU ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n_classes", [1000, 200])
def test_fp32_paper_selection(n_classes: int) -> None:
    r = _recipe("paper")
    nb = r["num_trainable_blocks"]
    model = timm.create_model(TIMM_NAME, pretrained=False, num_classes=n_classes)
    assert expected_trainable(model, nb) == PAPER[n_classes]
    rep = dequantize_last_blocks(model, n_blocks=nb, include_head=True)
    assert rep["n_replaced"] == 0                    # fp32: nothing to dequantise
    assert rep["n_already_fp32"] == 4 * nb + 1       # 16 block Linears + head
    bad = dequant_freeze(model, nb)
    assert bad == []
    assert trainable_count(model) == PAPER[n_classes]
    names = _trainable_names(model)
    assert _only_last_blocks_and_head(names, 12 - nb)
    assert "norm.weight" not in names and "norm.bias" not in names   # final norm stays frozen
    assert count_params(model)["trainable"] == PAPER[n_classes]


@pytest.mark.parametrize("n_classes", [1000, 200])
def test_fp32_legacy_selection_equals_paper(n_classes: int) -> None:
    """At FP32 every weight is float, so the July selection trains the same set."""
    model = timm.create_model(TIMM_NAME, pretrained=False, num_classes=n_classes)
    legacy_freeze(model, 4)
    assert trainable_count(model) == PAPER[n_classes]
    assert _only_last_blocks_and_head(_trainable_names(model))


# ── INT8 / INT4, CUDA ─────────────────────────────────────────────────────────

_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.fixture
def no_download(monkeypatch):
    """Force timm.create_model(pretrained=False) inside models.loader."""
    real = timm.create_model

    def _create(name, *args, **kwargs):
        kwargs["pretrained"] = False
        return real(name, *args, **kwargs)

    monkeypatch.setattr(timm, "create_model", _create)
    yield


def _cfg(n_classes: int, tmp_path: Path) -> dict:
    """base.yaml with Imagenette active (no fine-tuned base checkpoint), head
    width overridden to n_classes, through the real load_config()."""
    raw = yaml.safe_load((_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    raw["dataset"]["name"] = "imagenette"
    p = tmp_path / "base_imagenette.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = copy.deepcopy(load_config(str(p)))
    cfg["dataset"]["num_classes"] = n_classes
    assert not cfg["dataset"].get("finetuned_base")
    return cfg


@_needs_cuda
@pytest.mark.parametrize("precision", ["int8", "int4"])
@pytest.mark.parametrize("n_classes", [1000, 200])
def test_quantised_paper_selection(no_download, tmp_path, precision: str, n_classes: int) -> None:
    pytest.importorskip("bitsandbytes")
    r = _recipe("paper")
    nb = r["num_trainable_blocks"]
    model = load_model("deit_small", precision, _cfg(n_classes, tmp_path), device="cuda")
    # expected_trainable is measured BEFORE dequantisation (logical counts).
    assert expected_trainable(model, nb) == PAPER[n_classes]
    rep = dequantize_last_blocks(model, n_blocks=nb, include_head=True)
    assert rep["n_replaced"] == 4 * nb + 1
    assert rep[f"n_{precision}"] == 4 * nb + 1
    if precision == "int8":
        assert rep["padding_removed"] == {"head": (-(-n_classes // 16) * 16, n_classes)}
    bad = dequant_freeze(model, nb)
    assert bad == []
    assert trainable_count(model) == PAPER[n_classes]
    names = _trainable_names(model)
    assert _only_last_blocks_and_head(names, 12 - nb)
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    # The first 12 - nb blocks stay quantised.
    assert count_params(model)[f"n_bnb_{precision}"] == 4 * (12 - nb)
    # Still runs, and the head returns the real width.
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 224, 224, device="cuda"))
    assert out.shape == (2, n_classes)


@_needs_cuda
@pytest.mark.parametrize("precision", ["int8", "int4"])
@pytest.mark.parametrize("n_classes", [1000, 200])
def test_quantised_legacy_selection(no_download, tmp_path, precision: str, n_classes: int) -> None:
    pytest.importorskip("bitsandbytes")
    model = load_model("deit_small", precision, _cfg(n_classes, tmp_path), device="cuda")
    legacy_freeze(model, 4)
    assert trainable_count(model) == LEGACY_STORED[(precision, n_classes)]
    assert count_params(model)["trainable"] == LEGACY_LOGICAL[n_classes]
    names = _trainable_names(model)
    assert _only_last_blocks_and_head(names)
    # Only biases and LayerNorm affine terms: no Linear weight is trainable.
    assert all(n.endswith(".bias") or ".norm" in n for n in names), names
