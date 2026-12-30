"""
tests/test_attack_bounds.py

Pixel-space bounds of every L-inf attack the revision evaluates (CPU only,
tiny models, no download, no dataset):

  * FGSM (attacks/fgsm.py), PGD (attacks/pgd.py), logged PGD
    (attacks/pgd_logged.py): the un-normalised adversarial image stays in
    [0, 1] and ||adv - x||_inf <= eps in [0, 1] pixel space.
  * Combined FGSM -> PGD -> patch (attacks/combined.py):
      - project_clean=True: outside the patch window ||adv - x||_inf <= eps;
      - project_clean=False (the published behaviour, docs/AUDIT.md B3): PGD
        projects around the FGSM output, so outside the patch window the
        distance to the clean image EXCEEDS eps and reaches 2*eps (but never
        more). This pins down the audited paper behaviour.
  * pgd_logged(log_loss=True) returns a [steps + 1, B] loss log.

Inputs follow the repo convention: images are ImageNet-normalised with
base.yaml dataset.mean / dataset.std and every attack returns normalised
images.

    python -m pytest tests/test_attack_bounds.py -q
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")          # models.loader imports timm at module level
pytest.importorskip("yaml")
pytest.importorskip("torchattacks")

import torch.nn as nn  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import attacks.combined as combined_mod  # noqa: E402
import attacks.fgsm as fgsm_mod  # noqa: E402
import attacks.pgd as pgd_mod  # noqa: E402
from attacks.pgd_logged import build_pgd, pgd_logged  # noqa: E402
from models.loader import load_config  # noqa: E402

TOL = 1e-5
H = W = 32
PATCH = 8            # small patch for the 32x32 test images
PATCH_STEPS = 3
PATCH_OFFSET = (4, 12)


# ── helpers ───────────────────────────────────────────────────────────────────

def _cfg() -> dict:
    """base.yaml (absolute path, cwd-independent) with a small, fast patch."""
    cfg = copy.deepcopy(load_config(str(_ROOT / "configs" / "base.yaml")))
    cfg["patch"]["patch_size"] = PATCH
    cfg["patch"]["steps"] = PATCH_STEPS
    return cfg


def _mean_std(cfg: dict) -> tuple:
    mean_t = torch.tensor(cfg["dataset"]["mean"]).view(1, 3, 1, 1)
    std_t = torch.tensor(cfg["dataset"]["std"]).view(1, 3, 1, 1)
    return mean_t, std_t


class _ConvNet(nn.Module):
    """Small non-linear classifier (conv + relu + linear), 5 classes."""

    def __init__(self, n_classes: int = 5) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4 * H * W, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.relu(self.conv(x)).flatten(1))


class _LinearBinary(nn.Module):
    """Linear 2-class model. For CE, d loss / d x = p_other * (w_other - w_y),
    so the SIGN of the input gradient is the same at every point of input
    space (it does not depend on x). Every FGSM / PGD step therefore moves a
    pixel in the same direction, which makes the 2*eps overshoot of the
    unprojected combined attack deterministic."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3 * H * W, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


def _batch(cfg: dict, b: int = 4, n_classes: int = 5, seed: int = 0) -> tuple:
    """(normalised images, labels, clean pixel images) with pixels in [0, 1]."""
    g = torch.Generator().manual_seed(seed)
    px = torch.rand(b, 3, H, W, generator=g)
    mean_t, std_t = _mean_std(cfg)
    x = (px - mean_t) / std_t
    y = torch.randint(0, n_classes, (b,), generator=g)
    return x, y, px


def _to_px(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Normalised -> pixel space, NO clamp (so any overflow is visible)."""
    mean_t, std_t = _mean_std(cfg)
    return x * std_t + mean_t


def _outside_mask(row: int, col: int, ps: int) -> torch.Tensor:
    """(1, 1, H, W) bool mask, True outside the patch window."""
    m = torch.ones(1, 1, H, W, dtype=torch.bool)
    m[..., row:row + ps, col:col + ps] = False
    return m


def _assert_in_unit_range(adv_px: torch.Tensor) -> None:
    assert adv_px.min().item() >= -TOL, adv_px.min().item()
    assert adv_px.max().item() <= 1.0 + TOL, adv_px.max().item()


# ── FGSM / PGD / logged PGD ───────────────────────────────────────────────────

def _model(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return _ConvNet().eval()


def test_fgsm_within_eps_and_unit_range() -> None:
    cfg = _cfg()
    model = _model()
    x, y, px = _batch(cfg)
    adv = fgsm_mod.build_attack(model, cfg)(x, y)
    assert adv.shape == x.shape
    adv_px = _to_px(adv, cfg)
    _assert_in_unit_range(adv_px)
    linf = (adv_px - px).abs().max().item()
    assert linf <= cfg["fgsm"]["eps"] + TOL, linf
    # FGSM is a full eps step wherever the clamp does not bite.
    assert linf >= cfg["fgsm"]["eps"] - TOL, linf


def test_pgd_within_eps_and_unit_range() -> None:
    cfg = _cfg()
    cfg["pgd"]["steps"] = 5           # bounds do not depend on the step count
    model = _model()
    x, y, px = _batch(cfg)
    torch.manual_seed(1)
    adv = pgd_mod.build_attack(model, cfg)(x, y)
    adv_px = _to_px(adv, cfg)
    _assert_in_unit_range(adv_px)
    assert (adv_px - px).abs().max().item() <= cfg["pgd"]["eps"] + TOL


@pytest.mark.parametrize("random_start", [True, False])
def test_pgd_logged_within_eps_and_unit_range(random_start: bool) -> None:
    cfg = _cfg()
    model = _model()
    x, y, px = _batch(cfg)
    eps, alpha, steps = cfg["pgd"]["eps"], cfg["pgd"]["alpha"], 6
    torch.manual_seed(2)
    adv, loss = pgd_logged(model, x, y, eps, alpha, steps, cfg["dataset"]["mean"],
                           cfg["dataset"]["std"], random_start=random_start, log_loss=False)
    assert loss is None
    assert adv.shape == x.shape and adv.dtype == x.dtype and not adv.requires_grad
    adv_px = _to_px(adv, cfg)
    _assert_in_unit_range(adv_px)
    assert (adv_px - px).abs().max().item() <= eps + TOL


def test_pgd_logged_sweep_eps_override() -> None:
    """E5 sweep: a smaller eps passed to build_pgd is respected (cfg untouched)."""
    cfg = _cfg()
    eps_before = cfg["pgd"]["eps"]
    model = _model()
    x, y, px = _batch(cfg)
    eps = 2 / 255
    attack = build_pgd(model, cfg, eps=eps, alpha=0.25 * eps, steps=4)
    torch.manual_seed(3)
    adv = attack(x, y)
    assert cfg["pgd"]["eps"] == eps_before
    adv_px = _to_px(adv, cfg)
    _assert_in_unit_range(adv_px)
    assert (adv_px - px).abs().max().item() <= eps + TOL


def test_pgd_logged_loss_log_shape() -> None:
    cfg = _cfg()
    model = _model()
    x, y, _ = _batch(cfg, b=3)
    steps = 4
    torch.manual_seed(4)
    adv, loss = pgd_logged(model, x, y, cfg["pgd"]["eps"], cfg["pgd"]["alpha"], steps,
                           cfg["dataset"]["mean"], cfg["dataset"]["std"], log_loss=True)
    assert tuple(loss.shape) == (steps + 1, 3)
    assert loss.dtype == torch.float32 and loss.device.type == "cpu"
    assert torch.isfinite(loss).all()

    # Same through the LoggedPGD callable, both call forms.
    attack = build_pgd(model, cfg, steps=steps, log_loss=True)
    attack(x, y)
    assert tuple(attack.last_loss.shape) == (steps + 1, 3)
    attack(model, x, y)
    assert tuple(attack.last_loss.shape) == (steps + 1, 3)


def test_pgd_logged_restores_model_mode() -> None:
    cfg = _cfg()
    model = _model().train()
    x, y, _ = _batch(cfg)
    pgd_logged(model, x, y, cfg["pgd"]["eps"], cfg["pgd"]["alpha"], 2,
               cfg["dataset"]["mean"], cfg["dataset"]["std"])
    assert model.training


# ── Combined FGSM -> PGD -> patch ─────────────────────────────────────────────

def _combined(model: nn.Module, cfg: dict, project_clean: bool):
    return combined_mod.build_attack(model, cfg, project_clean=project_clean,
                                     patch_location="fixed", patch_offset=PATCH_OFFSET)


@pytest.mark.parametrize("model_kind", ["conv", "linear"])
def test_combined_project_clean_within_eps_outside_patch(model_kind: str) -> None:
    cfg = _cfg()
    cfg["pgd"]["steps"] = 10
    torch.manual_seed(0)
    model = (_ConvNet() if model_kind == "conv" else _LinearBinary()).eval()
    n_classes = 5 if model_kind == "conv" else 2
    x, y, px = _batch(cfg, n_classes=n_classes)
    attack = _combined(model, cfg, project_clean=True)
    torch.manual_seed(5)
    adv = attack(x, y)
    assert attack.last_location == PATCH_OFFSET
    adv_px = _to_px(adv, cfg)
    _assert_in_unit_range(adv_px)
    out = _outside_mask(*PATCH_OFFSET, PATCH).expand_as(adv_px)
    linf_out = (adv_px - px).abs()[out].max().item()
    assert linf_out <= cfg["pgd"]["eps"] + TOL, linf_out


def test_combined_unprojected_reaches_two_eps_outside_patch() -> None:
    """project_clean=False (paper behaviour): outside the patch the perturbation
    exceeds eps and equals fgsm_eps + pgd_eps (= 2*eps) wherever no [0, 1]
    clamp bites, never more.

    Why it is deterministic: with _LinearBinary the input-gradient sign is
    constant, so FGSM moves each pixel by eps*s, PGD (random start in the
    eps-ball around the FGSM output, 10 steps of alpha = 2/255, 20/255 > 2*eps
    of travel) ends at FGSM output + eps*s, and the patch leaves pixels outside
    its window untouched. Pixels with clean value in [2*eps, 1 - 2*eps] (most
    of them) therefore sit exactly 2*eps from the clean image.
    """
    cfg = _cfg()
    cfg["pgd"]["steps"] = 10
    eps_f, eps_p = cfg["fgsm"]["eps"], cfg["pgd"]["eps"]
    torch.manual_seed(0)
    model = _LinearBinary().eval()
    x, y, px = _batch(cfg, n_classes=2)
    attack = _combined(model, cfg, project_clean=False)
    torch.manual_seed(6)
    adv = attack(x, y)
    adv_px = _to_px(adv, cfg)
    _assert_in_unit_range(adv_px)
    out = _outside_mask(*PATCH_OFFSET, PATCH).expand_as(adv_px)
    linf_out = (adv_px - px).abs()[out].max().item()
    assert linf_out <= eps_f + eps_p + TOL, linf_out
    assert linf_out > max(eps_f, eps_p) + 1e-3, f"expected > eps, got {linf_out}"
    assert linf_out == pytest.approx(eps_f + eps_p, abs=1e-4)


def test_combined_unprojected_never_exceeds_two_eps_nonlinear() -> None:
    """Upper bound of the paper behaviour on a non-linear model."""
    cfg = _cfg()
    cfg["pgd"]["steps"] = 5
    model = _model()
    x, y, px = _batch(cfg)
    attack = _combined(model, cfg, project_clean=False)
    torch.manual_seed(7)
    adv_px = _to_px(attack(x, y), cfg)
    _assert_in_unit_range(adv_px)
    out = _outside_mask(*PATCH_OFFSET, PATCH).expand_as(adv_px)
    linf_out = (adv_px - px).abs()[out].max().item()
    assert linf_out <= cfg["fgsm"]["eps"] + cfg["pgd"]["eps"] + TOL


def test_combined_config_default_is_paper_behaviour() -> None:
    """build_attack without project_clean falls back to config / False."""
    cfg = _cfg()
    cfg.pop("combined", None)
    attack = combined_mod.build_attack(_model(), cfg)
    assert attack.project_clean is False
    cfg["combined"] = {"project_clean": True}
    attack = combined_mod.build_attack(_model(), cfg)
    assert attack.project_clean is True
