"""
attacks/pgd_logged.py

Manual L-inf PGD with optional per-step, per-image loss logging (E4b) and
overridable eps / alpha / steps (E5 epsilon sweep).

Semantics match torchattacks.PGD as attacks/pgd.py configures it
(set_normalization_used(mean, std), set_model_training_mode(False)):
  * inputs are ImageNet-normalised; they are un-normalised to pixel space with
    x * std + mean (no clamp, exactly torchattacks' inverse_normalize), the
    model always receives (x_pix - mean) / std;
  * random start: x0 = clamp(x + U(-eps, eps), 0, 1), drawn with
    torch.empty_like(x).uniform_(-eps, eps) -- the same RNG call torchattacks
    makes, so with the same torch seed the start point is the same;
  * each step: CE loss (mean reduction) -> x <- x + alpha * sign(grad),
    delta = clamp(x - x_clean, -eps, eps), x <- clamp(x_clean + delta, 0, 1);
  * the model is put in eval mode for the attack and its previous mode is
    restored afterwards;
  * the FINAL iterate is returned (no best-loss tracking), re-normalised.

The loss is computed on logits cast to float32, so gradients reach the input
through the bitsandbytes layers (fp16 compute inside) with an fp32 loss.
All parameters come from configs/base.yaml unless overridden by the caller.

Usage:
    from attacks.pgd_logged import build_pgd
    attack = build_pgd(model, cfg, eps=4/255, alpha=1/255, steps=10)
    adv = attack(images, labels)            # same call form as the other attacks
    adv = attack(model, images, labels)     # CLAUDE.md form also accepted
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.loader import load_config  # noqa: F401 — re-exported for convenience


def _logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Forward `x` and return plain float32 logits (unwraps HF-style `.logits`)."""
    out = model(x)
    out = out.logits if hasattr(out, "logits") else out
    return out.float()


def pgd_logged(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    mean: list,
    std: list,
    random_start: bool = True,
    log_loss: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """L-inf PGD on ImageNet-normalised inputs (torchattacks.PGD semantics).

    Args:
        model:        Classifier returning logits (or an object with .logits).
        images:       Normalised batch (B, C, H, W).
        labels:       Ground-truth class indices (B,).
        eps:          L-inf radius in [0, 1] pixel space.
        alpha:        Step size in pixel space.
        steps:        Number of PGD iterations.
        mean, std:    Normalisation constants (lists of C floats).
        random_start: Start from x + U(-eps, eps) (clamped to [0, 1]).
        log_loss:     Also return per-image CE at every iterate.

    Returns:
        (adv_images, per_step_loss): adv_images is normalised, same shape,
        dtype and device as `images`. per_step_loss is a float32 CPU tensor
        [steps + 1, B] (row 0 = starting point, row k = after k updates) when
        log_loss, else None. It costs one extra no-grad forward for row `steps`.
    """
    C = images.shape[1]
    mean_t = torch.tensor(mean, dtype=images.dtype, device=images.device).view(1, C, 1, 1)
    std_t = torch.tensor(std, dtype=images.dtype, device=images.device).view(1, C, 1, 1)

    x_clean = (images.clone().detach() * std_t + mean_t)  # torchattacks inverse_normalize
    labels = labels.clone().detach().to(images.device)

    was_training = model.training
    model.eval()
    per_step: list[torch.Tensor] = []
    try:
        adv = x_clean.clone().detach()
        if random_start:
            adv = adv + torch.empty_like(adv).uniform_(-eps, eps)
            adv = torch.clamp(adv, min=0, max=1).detach()

        for _ in range(int(steps)):
            adv.requires_grad = True
            logits = _logits(model, (adv - mean_t) / std_t)
            if log_loss:
                per_img = F.cross_entropy(logits, labels, reduction="none")
                per_step.append(per_img.detach().cpu())
                cost = per_img.mean()
            else:
                cost = F.cross_entropy(logits, labels)
            grad = torch.autograd.grad(cost, adv, retain_graph=False, create_graph=False)[0]
            adv = adv.detach() + alpha * grad.sign()
            delta = torch.clamp(adv - x_clean, min=-eps, max=eps)
            adv = torch.clamp(x_clean + delta, min=0, max=1).detach()

        if log_loss:
            with torch.no_grad():
                logits = _logits(model, (adv - mean_t) / std_t)
                per_step.append(F.cross_entropy(logits, labels, reduction="none").cpu())
    finally:
        model.train(was_training)

    adv_images = ((adv - mean_t) / std_t).detach()
    loss_tensor = torch.stack(per_step).float() if log_loss else None
    return adv_images, loss_tensor


class LoggedPGD:
    """Callable PGD attack bound to a model, with the repo's attack call forms.

    `attack(images, labels)` (as torchattacks / PatchAttack / eval_core call
    attacks) or `attack(model, images, labels)` (CLAUDE.md form; the given
    model is used instead of the bound one). The per-step loss of the last
    call is kept in `last_loss` when log_loss=True.

    Args:
        model:        Bound classifier.
        eps, alpha:   Pixel-space radius and step.
        steps:        PGD iterations.
        mean, std:    Normalisation constants.
        random_start: Uniform random start in the eps-ball.
        log_loss:     Record per-step per-image CE in `last_loss`.
    """

    def __init__(
        self,
        model: nn.Module,
        eps: float,
        alpha: float,
        steps: int,
        mean: list,
        std: list,
        random_start: bool = True,
        log_loss: bool = False,
    ) -> None:
        self.model = model
        self.eps = float(eps)
        self.alpha = float(alpha)
        self.steps = int(steps)
        self.mean = list(mean)
        self.std = list(std)
        self.random_start = bool(random_start)
        self.log_loss = bool(log_loss)
        self.last_loss: torch.Tensor | None = None

    @property
    def params(self) -> dict:
        """Attack parameters, e.g. for an attack signature in metrics.json."""
        return {"name": "pgd", "eps": self.eps, "alpha": self.alpha, "steps": self.steps,
                "random_start": self.random_start, "lib": "attacks.pgd_logged"}

    def __call__(self, *args: object) -> torch.Tensor:
        """Run PGD; accepts (images, labels) or (model, images, labels)."""
        if len(args) == 3 and isinstance(args[0], nn.Module):
            model, images, labels = args
        elif len(args) == 2:
            model, (images, labels) = self.model, args
        else:
            raise TypeError("LoggedPGD expects (images, labels) or (model, images, labels)")
        adv, loss = pgd_logged(model, images, labels, self.eps, self.alpha, self.steps,
                               self.mean, self.std, random_start=self.random_start,
                               log_loss=self.log_loss)
        self.last_loss = loss
        return adv


def build_pgd(
    model: nn.Module,
    cfg: dict,
    eps: float | None = None,
    alpha: float | None = None,
    steps: int | None = None,
    random_start: bool = True,
    log_loss: bool = False,
) -> LoggedPGD:
    """Build a LoggedPGD; eps / alpha / steps default to cfg["pgd"] (base.yaml).

    Overrides never mutate cfg, so an epsilon sweep needs no base.yaml edit.

    Args:
        model:        Classifier in eval mode.
        cfg:          Parsed base.yaml config (needs pgd.* and dataset.mean/std).
        eps, alpha, steps: Optional overrides of cfg["pgd"].
        random_start: Uniform random start (torchattacks.PGD default True).
        log_loss:     Record per-step per-image CE on the returned attack.

    Returns:
        A LoggedPGD instance.
    """
    p = cfg["pgd"]
    return LoggedPGD(
        model,
        eps=p["eps"] if eps is None else eps,
        alpha=p["alpha"] if alpha is None else alpha,
        steps=p["steps"] if steps is None else steps,
        mean=cfg["dataset"]["mean"],
        std=cfg["dataset"]["std"],
        random_start=random_start,
        log_loss=log_loss,
    )


# Sanity check — run directly: compares with torchattacks.PGD under the same seed
if __name__ == "__main__":
    from models.loader import load_model
    import attacks.pgd as pgd_mod

    cfg = load_config()
    print("=== Sanity check: logged PGD on DeiT-S FP32 ===\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model("deit_small", "fp32", cfg, device=device)

    mean_t = torch.tensor(cfg["dataset"]["mean"], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(cfg["dataset"]["std"], device=device).view(1, 3, 1, 1)
    dummy_pix = torch.rand(2, 3, 224, 224, device=device)
    dummy_images = (dummy_pix - mean_t) / std_t   # normalised, like the dataloader
    dummy_labels = torch.zeros(2, dtype=torch.long, device=device)

    attack = build_pgd(model, cfg, log_loss=True)
    torch.manual_seed(0)
    adv = attack(dummy_images, dummy_labels)

    ref_attack = pgd_mod.build_attack(model, cfg)
    torch.manual_seed(0)
    ref = ref_attack(dummy_images, dummy_labels)

    linf = ((adv - dummy_images) * std_t).abs().max().item()
    print(f"[pgd_logged] Output shape        : {tuple(adv.shape)}")
    print(f"[pgd_logged] Pixel L-inf         : {linf:.5f} (eps {cfg['pgd']['eps']:.5f})")
    print(f"[pgd_logged] Loss log shape      : {tuple(attack.last_loss.shape)}")
    print(f"[pgd_logged] Loss first -> last  : {attack.last_loss[0].tolist()} -> {attack.last_loss[-1].tolist()}")
    print(f"[pgd_logged] Max |adv - torchattacks| (pixel): "
          f"{((adv - ref) * std_t).abs().max().item():.6f}")
