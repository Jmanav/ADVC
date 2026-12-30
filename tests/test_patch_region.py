"""
tests/test_patch_region.py

attacks/patch.py placement (E6 fixed-location patch; CPU only, tiny model):

  * location="fixed", offset=(r, c): pixels outside rows r:r+32, cols c:c+32
    are unchanged (pixel space, tol 1e-5), the window itself changes, and
    last_location == (r, c), for every batch.
  * location="random": only the last_location window changes.
  * invalid placements raise ValueError.

The patch size is the paper's 32 (base.yaml patch.patch_size); the number of
optimisation steps is overridden to 3 on a config copy for speed.

    python -m pytest tests/test_patch_region.py -q
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")          # models.loader imports timm at module level
pytest.importorskip("yaml")

import torch.nn as nn  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from attacks.patch import PatchAttack, build_attack  # noqa: E402
from models.loader import load_config  # noqa: E402

TOL = 1e-5
H = W = 64
STEPS = 3


def _cfg() -> dict:
    cfg = copy.deepcopy(load_config(str(_ROOT / "configs" / "base.yaml")))
    cfg["patch"]["steps"] = STEPS
    return cfg


class _Net(nn.Module):
    """Tiny classifier: conv -> global average pool -> linear (5 classes)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(8, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.relu(self.conv(x)).mean(dim=(2, 3)))


def _setup(cfg: dict, seed: int = 0, b: int = 2) -> tuple:
    torch.manual_seed(seed)
    model = _Net().eval()
    g = torch.Generator().manual_seed(seed + 100)
    px = torch.rand(b, 3, H, W, generator=g)
    mean_t = torch.tensor(cfg["dataset"]["mean"]).view(1, 3, 1, 1)
    std_t = torch.tensor(cfg["dataset"]["std"]).view(1, 3, 1, 1)
    x = (px - mean_t) / std_t
    y = torch.randint(0, 5, (b,), generator=g)
    return model, x, y, px, mean_t, std_t


def _check_window(adv: torch.Tensor, px: torch.Tensor, mean_t, std_t,
                  row: int, col: int, ps: int) -> None:
    """Outside the window: unchanged. Inside: changed somewhere, in [0, 1]."""
    adv_px = adv * std_t + mean_t
    inside = torch.zeros(1, 1, H, W, dtype=torch.bool)
    inside[..., row:row + ps, col:col + ps] = True
    inside = inside.expand_as(adv_px)
    diff = (adv_px - px).abs()
    assert diff[~inside].max().item() <= TOL, diff[~inside].max().item()
    assert diff[inside].max().item() > 1e-3, "patch window was not modified"
    assert adv_px.min().item() >= -TOL and adv_px.max().item() <= 1.0 + TOL


@pytest.mark.parametrize("offset", [(0, 0), (10, 20), (32, 32), (5, 0)])
def test_fixed_offset_only_changes_window(offset: tuple) -> None:
    cfg = _cfg()
    ps = cfg["patch"]["patch_size"]
    assert ps == 32
    model, x, y, px, mean_t, std_t = _setup(cfg)
    attack = build_attack(model, cfg, location="fixed", offset=offset)
    assert attack.steps == STEPS
    adv = attack(x, y)
    assert adv.shape == x.shape
    assert attack.last_location == tuple(offset)
    _check_window(adv, px, mean_t, std_t, *offset, ps)


def test_fixed_offset_same_for_every_batch() -> None:
    cfg = _cfg()
    ps = cfg["patch"]["patch_size"]
    model, x, y, px, mean_t, std_t = _setup(cfg)
    attack = build_attack(model, cfg, location="fixed", offset=(7, 9))
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        adv = attack(x, y)
        assert attack.last_location == (7, 9)
        _check_window(adv, px, mean_t, std_t, 7, 9, ps)


def test_fixed_offset_from_config_keys() -> None:
    """patch.location / patch.offset config keys are honoured when no override."""
    cfg = _cfg()
    cfg["patch"]["location"] = "fixed"
    cfg["patch"]["offset"] = [3, 4]
    model, x, y, px, mean_t, std_t = _setup(cfg)
    attack = build_attack(model, cfg)
    adv = attack(x, y)
    assert attack.last_location == (3, 4)
    _check_window(adv, px, mean_t, std_t, 3, 4, cfg["patch"]["patch_size"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_only_changes_last_location_window(seed: int) -> None:
    cfg = _cfg()
    ps = cfg["patch"]["patch_size"]
    model, x, y, px, mean_t, std_t = _setup(cfg, seed=seed)
    attack = build_attack(model, cfg)            # default: random (published behaviour)
    assert attack.location == "random"
    torch.manual_seed(seed)
    adv = attack(x, y)
    row, col = attack.last_location
    assert 0 <= row <= H - ps and 0 <= col <= W - ps
    _check_window(adv, px, mean_t, std_t, row, col, ps)


def test_invalid_placements_raise() -> None:
    cfg = _cfg()
    model, x, y, _, _, _ = _setup(cfg)
    common = dict(model=model, patch_size=32, steps=1, lr=0.05,
                  mean=cfg["dataset"]["mean"], std=cfg["dataset"]["std"])
    with pytest.raises(ValueError):
        PatchAttack(**common, location="corner")
    with pytest.raises(ValueError):
        PatchAttack(**common, location="fixed", offset=None)
    with pytest.raises(ValueError):
        PatchAttack(**common, location="fixed", offset=(1, 2, 3))
    with pytest.raises(ValueError):
        PatchAttack(**common, location="fixed", offset=(-1, 0))
    with pytest.raises(ValueError):
        PatchAttack(**common, location="fixed", offset=(0, -5))
    # Valid at construction, but the window does not fit a 64x64 image.
    too_far = PatchAttack(**common, location="fixed", offset=(H - 31, 0))
    with pytest.raises(ValueError):
        too_far(x, y)
    too_far = PatchAttack(**common, location="fixed", offset=(0, W - 31))
    with pytest.raises(ValueError):
        too_far(x, y)
    # Through build_attack as well.
    with pytest.raises(ValueError):
        build_attack(model, cfg, location="fixed", offset=(-3, 3))


def test_revision_fixed_offset_fits_224() -> None:
    """configs/revision.yaml patch.fixed_offset must fit a 224x224 input."""
    yaml = pytest.importorskip("yaml")
    rev = yaml.safe_load((_ROOT / "configs" / "revision.yaml").read_text())
    r, c = rev["patch"]["fixed_offset"]
    ps = _cfg()["patch"]["patch_size"]
    assert 0 <= r and r + ps <= 224 and 0 <= c and c + ps <= 224
