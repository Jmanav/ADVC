"""
attacks/combined.py

Combined attack: chains FGSM → PGD → Patch sequentially on each batch.
The output of each attack is the input to the next.
All parameters come from configs/base.yaml — never hardcode values here.

Usage:
    from attacks.combined import load_config, build_attack
    cfg = load_config()
    attack = build_attack(model, config=cfg)
    adv_images = attack(images, labels)
"""

import torch
from models.loader import load_config  # noqa: F401 — re-exported for convenience
import attacks.fgsm as fgsm_mod
import attacks.pgd as pgd_mod
import attacks.patch as patch_mod


class CombinedAttack:
    """
    Sequential combination attack: FGSM → PGD → Patch.

    Each attack is applied in order; the adversarial output of one becomes
    the input of the next.  All three attacks share the same labels and
    operate in ImageNet-normalised space.

    project_clean=False (default, the published behaviour): PGD projects
    around its own input (the FGSM output), so the L-inf distance to the
    clean image can reach fgsm_eps + pgd_eps (2*eps; docs/AUDIT.md B3).

    project_clean=True: after FGSM and again after PGD, the cumulative
    perturbation is projected onto B_inf(x_clean, eps) in [0, 1] pixel space
    (x_clean = the un-normalised input, as torchattacks un-normalises it),
    clamped to [0, 1] and re-normalised; then the patch is applied.

    Args:
        fgsm:  Configured FGSM attack instance.
        pgd:   Configured PGD attack instance.
        patch: Configured PatchAttack instance.
        project_clean: See above.
        eps:   Projection radius in [0, 1] pixel space (required if project_clean).
        mean:  Normalisation mean, list of 3 floats (required if project_clean).
        std:   Normalisation std, list of 3 floats (required if project_clean).
    """

    def __init__(
        self,
        fgsm,
        pgd,
        patch,
        project_clean: bool = False,
        eps: float | None = None,
        mean: list | None = None,
        std: list | None = None,
    ) -> None:
        self.fgsm = fgsm
        self.pgd = pgd
        self.patch = patch
        self.project_clean = bool(project_clean)
        if self.project_clean and (eps is None or mean is None or std is None):
            raise ValueError("project_clean=True needs eps, mean and std")
        self.eps = eps
        self.mean = mean
        self.std = std

    @property
    def last_location(self) -> tuple[int, int] | None:
        """(row, col) of the patch window used in the last call (from the PatchAttack)."""
        return getattr(self.patch, "last_location", None)

    def _project_to_clean(
        self,
        adv: torch.Tensor,
        x_clean_pix: torch.Tensor,
        mean_t: torch.Tensor,
        std_t: torch.Tensor,
    ) -> torch.Tensor:
        """Project normalised `adv` onto B_inf(x_clean_pix, eps) ∩ [0,1] in pixel
        space and return it re-normalised."""
        adv_pix = adv.detach() * std_t + mean_t
        delta = torch.clamp(adv_pix - x_clean_pix, min=-self.eps, max=self.eps)
        adv_pix = torch.clamp(x_clean_pix + delta, min=0.0, max=1.0)
        return ((adv_pix - mean_t) / std_t).detach()

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply FGSM → PGD → Patch sequentially.

        Args:
            images: ImageNet-normalised input batch, shape (N, 3, H, W).
            labels: Ground-truth class indices, shape (N,).

        Returns:
            adv_images: Adversarial batch (still normalised), same shape and
                        device as images.
        """
        if not self.project_clean:
            adv = self.fgsm(images, labels)
            adv = self.pgd(adv, labels)
            adv = self.patch(adv, labels)
            return adv

        C = images.shape[1]
        mean_t = torch.tensor(self.mean, dtype=images.dtype, device=images.device).view(1, C, 1, 1)
        std_t = torch.tensor(self.std, dtype=images.dtype, device=images.device).view(1, C, 1, 1)
        # Same un-normalisation torchattacks applies to its input (no clamp
        # there; clamping here only removes float round-off outside [0, 1]).
        x_clean_pix = (images.detach() * std_t + mean_t).clamp(0.0, 1.0)

        adv = self.fgsm(images, labels)
        adv = self._project_to_clean(adv, x_clean_pix, mean_t, std_t)
        adv = self.pgd(adv, labels)
        adv = self._project_to_clean(adv, x_clean_pix, mean_t, std_t)
        adv = self.patch(adv, labels)
        return adv


def build_attack(
    model: torch.nn.Module,
    config: dict,
    project_clean: bool | None = None,
    patch_location: str | None = None,
    patch_offset: tuple[int, int] | None = None,
    eps: float | None = None,
) -> CombinedAttack:
    """
    Build a combined FGSM+PGD+Patch attack bound to the given model.

    Defaults reproduce the published attack: project_clean falls back to the
    optional config key `combined.project_clean` and then to False; the patch
    placement falls back to patch.build_attack's own defaults ("random").

    Args:
        model:          A torch.nn.Module in eval mode.
        config:         Parsed base.yaml config dict.
        project_clean:  Project onto B_inf(x_clean, eps) after FGSM and PGD.
        patch_location: Optional "random" / "fixed" passed to the patch attack.
        patch_offset:   Optional (row, col) for a fixed patch window.
        eps:            Projection radius; defaults to config["pgd"]["eps"].

    Returns:
        attack: CombinedAttack instance ready for inference.
    """
    if project_clean is None:
        project_clean = bool((config.get("combined") or {}).get("project_clean", False))
    fgsm = fgsm_mod.build_attack(model, config)
    pgd = pgd_mod.build_attack(model, config)
    patch = patch_mod.build_attack(model, config, location=patch_location, offset=patch_offset)
    return CombinedAttack(
        fgsm=fgsm,
        pgd=pgd,
        patch=patch,
        project_clean=project_clean,
        eps=float(config["pgd"]["eps"]) if eps is None else float(eps),
        mean=config["dataset"]["mean"],
        std=config["dataset"]["std"],
    )


def run_attack(
    attack: CombinedAttack,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Generate adversarial examples for a batch.

    Args:
        attack: A configured CombinedAttack instance.
        images: ImageNet-normalised input batch, shape (N, 3, H, W).
        labels: Ground-truth class indices, shape (N,).

    Returns:
        adv_images: Adversarial batch, same shape and device as images.
    """
    return attack(images, labels)


def print_attack_info(config: dict) -> None:
    """Print a quick summary of the configured combined attack."""
    print(f"[combined] Attack  : FGSM → PGD → Patch (sequential)")
    print(f"           fgsm    : eps={config['fgsm']['eps']:.5f} ({round(config['fgsm']['eps']*255)}/255)")
    print(f"           pgd     : eps={config['pgd']['eps']:.5f}, alpha={config['pgd']['alpha']:.5f}, steps={config['pgd']['steps']}")
    print(f"           patch   : size={config['patch']['patch_size']}x{config['patch']['patch_size']}, steps={config['patch']['steps']}")


# Sanity check — run directly to verify attack builds and runs
if __name__ == "__main__":
    from models.loader import load_model

    cfg = load_config()
    print("=== Sanity check: Combined attack on DeiT-S FP32 ===\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model("deit_small", "fp32", cfg, device=device)

    print_attack_info(cfg)

    attack = build_attack(model, cfg)

    dummy_images = torch.rand(2, 3, 224, 224).to(device)
    dummy_labels = torch.zeros(2, dtype=torch.long).to(device)

    adv_images = run_attack(attack, dummy_images, dummy_labels)

    print(f"\n[combined] Input  shape : {dummy_images.shape}")
    print(f"[combined] Output shape : {adv_images.shape}")
    print(f"[combined] Max pixel delta : {(adv_images - dummy_images).abs().max():.5f}")
