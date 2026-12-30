"""
tests/test_quant_applied.py  (CUDA + bitsandbytes only)

Checks that load_model() really quantises DeiT-S, on the Imagenette config
(1000-way frozen ImageNet head, no fine-tuned base checkpoint needed):

  * all 49 Linear layers (12 blocks x {qkv, proj, fc1, fc2} + head) are bnb
    Linear8bitLt (int8) / Linear4bit (int4); no plain nn.Linear is left;
  * count_params total_bytes: int8 < fp32 and int4 < int8;
  * dequantize_linear(layer)(x) is close to layer(x) on a random input;
  * build_fakequant_twin() leaves the original model's modules untouched and
    gives an all-fp32 twin whose logits track the quantised model.

Tolerances (cosine similarity, not bit equality):
  * INT8: bnb Linear8bitLt with threshold 0.0 quantises the fp16-cast
    ACTIVATIONS per row to int8 inside MatMul8bitLt, while the dequantised
    fp32 Linear does not, so the outputs differ by activation rounding
    (~1/127 relative per row). Per layer: cosine > 0.99. Whole model through
    12 blocks: cosine > 0.95 (GPU-unconfirmed assumption, see report).
  * INT4: both use the same dequantised NF4 weight; bnb computes in fp16, the
    twin in fp32. Per layer and whole model: cosine > 0.999.

Needs the pretrained timm weights (HF download or cache); skips if they
cannot be fetched.

    python -m pytest tests/test_quant_applied.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("yaml")
bnb = pytest.importorskip("bitsandbytes")

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.loader import (  # noqa: E402
    build_fakequant_twin,
    count_params,
    dequantize_linear,
    load_config,
    load_model,
)

N_LINEAR = 49   # 12 blocks x 4 Linears + head
BNB_CLS = {"int8": "Linear8bitLt", "int4": "Linear4bit"}


@pytest.fixture(scope="module")
def imagenette_cfg(tmp_path_factory) -> dict:
    """base.yaml with dataset.name switched to imagenette, loaded through the
    real load_config() (which flattens the active dataset sub-block)."""
    yaml = pytest.importorskip("yaml")
    raw = yaml.safe_load((_ROOT / "configs" / "base.yaml").read_text())
    raw["dataset"]["name"] = "imagenette"
    p = tmp_path_factory.mktemp("cfg") / "base_imagenette.yaml"
    p.write_text(yaml.safe_dump(raw))
    cfg = load_config(str(p))
    assert cfg["dataset"]["num_classes"] == 1000
    assert not cfg["dataset"].get("finetuned_base")
    return cfg


@pytest.fixture(scope="module")
def pretrained_ok(imagenette_cfg) -> None:
    """Skip the module if timm cannot fetch the pretrained DeiT-S weights."""
    import timm
    try:
        timm.create_model(imagenette_cfg["models"]["deit_small"]["timm_name"], pretrained=True)
    except Exception as e:  # noqa: BLE001 — no internet / no HF cache
        pytest.skip(f"pretrained DeiT-S weights unavailable: {type(e).__name__}: {e}")


_CACHE: dict = {}


def _model(cfg: dict, precision: str) -> torch.nn.Module:
    if precision not in _CACHE:
        _CACHE[precision] = load_model("deit_small", precision, cfg, device="cuda")
    return _CACHE[precision]


def _linears(model: torch.nn.Module) -> list:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _logits(out):
    return out.logits if hasattr(out, "logits") else out


@pytest.mark.parametrize("precision", ["int8", "int4"])
def test_all_linears_quantised(imagenette_cfg, pretrained_ok, precision: str) -> None:
    model = _model(imagenette_cfg, precision)
    cls = getattr(bnb.nn, BNB_CLS[precision])
    lins = _linears(model)          # bnb Linear classes subclass nn.Linear
    assert len(lins) == N_LINEAR, [n for n, _ in lins]
    not_q = [n for n, m in lins if not isinstance(m, cls)]
    assert not not_q, f"not {BNB_CLS[precision]}: {not_q}"
    counts = count_params(model)
    assert counts[f"n_bnb_{precision}"] == N_LINEAR
    other = "int4" if precision == "int8" else "int8"
    assert counts[f"n_bnb_{other}"] == 0


def test_fp32_has_no_bnb_layers(imagenette_cfg, pretrained_ok) -> None:
    model = _model(imagenette_cfg, "fp32")
    counts = count_params(model)
    assert counts["n_bnb_int8"] == counts["n_bnb_int4"] == 0
    assert len(_linears(model)) == N_LINEAR
    # 22,050,664 = DeiT-S with the 1000-way head (timm deit_small_patch16_224).
    assert counts["total"] == 22_050_664


def test_bytes_shrink_with_precision(imagenette_cfg, pretrained_ok) -> None:
    b = {p: count_params(_model(imagenette_cfg, p)) for p in ("fp32", "int8", "int4")}
    assert b["int8"]["total_bytes"] < b["fp32"]["total_bytes"]
    assert b["int4"]["total_bytes"] < b["int8"]["total_bytes"]
    # Logical element counts do not change with precision (padding excluded).
    assert b["int8"]["total"] == b["fp32"]["total"] == b["int4"]["total"]


@pytest.mark.parametrize("precision,min_cos", [("int8", 0.99), ("int4", 0.999)])
@pytest.mark.parametrize("layer", ["blocks.0.attn.qkv", "blocks.5.mlp.fc2", "blocks.11.mlp.fc1", "head"])
def test_dequantize_linear_matches_bnb(imagenette_cfg, pretrained_ok, precision: str,
                                       min_cos: float, layer: str) -> None:
    model = _model(imagenette_cfg, precision)
    mod = model.get_submodule(layer)
    lin = dequantize_linear(mod)
    assert type(lin) is torch.nn.Linear
    assert lin.weight.dtype == torch.float32 and not lin.weight.requires_grad
    if layer == "head":
        assert lin.out_features == 1000          # INT8 padding rows (1008) sliced off
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(8, mod.in_features, device="cuda", generator=g)
    with torch.no_grad():
        ref = mod(x)
        out = lin(x)
    assert ref.shape == out.shape
    c = _cos(ref, out)
    assert c > min_cos, f"{precision} {layer}: cosine {c}"
    # The layer itself is unchanged by dequantize_linear.
    assert isinstance(mod, getattr(bnb.nn, BNB_CLS[precision]))


@pytest.mark.parametrize("precision,min_cos", [("int8", 0.95), ("int4", 0.999)])
def test_fakequant_twin(imagenette_cfg, pretrained_ok, precision: str, min_cos: float) -> None:
    model = _model(imagenette_cfg, precision)
    cls = getattr(bnb.nn, BNB_CLS[precision])
    types_before = {n: type(m) for n, m in model.named_modules()}
    ids_before = {n: id(m) for n, m in model.named_modules()}

    twin = build_fakequant_twin(model)

    # Original untouched: same module objects, same types, still 49 bnb layers.
    assert {n: type(m) for n, m in model.named_modules()} == types_before
    assert {n: id(m) for n, m in model.named_modules()} == ids_before
    assert sum(isinstance(m, cls) for m in model.modules()) == N_LINEAR

    # Twin: no bnb layer, 49 plain fp32 Linears, frozen, nothing shared.
    assert count_params(twin)["n_bnb_int8"] == count_params(twin)["n_bnb_int4"] == 0
    lins = _linears(twin)
    assert len(lins) == N_LINEAR and all(type(m) is torch.nn.Linear for _, m in lins)
    assert all(m.weight.dtype == torch.float32 for _, m in lins)
    assert not any(p.requires_grad for p in twin.parameters())
    orig_ids = {id(m) for m in model.modules()}
    assert not any(id(m) in orig_ids for m in twin.modules())
    assert twin.training == model.training

    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(4, 3, 224, 224, device="cuda", generator=g)
    with torch.no_grad():
        ref = _logits(model(x)).float()
        out = _logits(twin(x)).float()
    assert ref.shape == out.shape == (4, 1000)
    assert torch.isfinite(out).all()
    c = _cos(ref, out)
    assert c > min_cos, f"{precision} twin logits cosine {c}"
