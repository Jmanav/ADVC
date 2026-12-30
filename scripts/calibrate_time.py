#!/usr/bin/env python
"""
scripts/calibrate_time.py: measure GPU timings, then estimate GPU-hours of job queues.

Calibrate (on the Kaggle GPU; writes <root>/_calibration/calibration.json):
    python scripts/calibrate_time.py                       # both datasets, fp32/int8/int4
    python scripts/calibrate_time.py --smoke               # tiny sizes, < 2 min
    python scripts/calibrate_time.py --datasets tiny --precisions int8

Estimate (reads calibration.json; no GPU needed):
    python scripts/calibrate_time.py --estimate queues/tier1.txt queues/tier2.txt [--shards 2]

What is measured, per dataset head (imagenette 1000-way, tiny 200-way) and precision,
on synthetic in-range batches (GPU only; data loading measured separately):
  * forward and forward+backward-to-input throughput at the eval batch size
    (revision.yaml eval.batch_size = 32; for INT8 this also verifies that batch > 16
    works thanks to the head padding, RESULTS_LOG R-002);
  * one training step at base.yaml defense.batch_size (16): FGSM adversary on the
    adversarial half (1 fwd+bwd to the input) + 1 fwd+bwd update + AdamW step, for
    (a) the July "frozen" parameter set (float params of the last 4 blocks + head) and
    (b) the Section-1 set after models.loader.dequantize_last_blocks(4, include_head);
  * torchattacks PGD-20 on 200 images, the patch attack (150 steps) on 64 images and
    FGSM on 200 images, at the eval batch size (smoke: 32 images, PGD-2, patch-5);
  * model load time; eval/train DataLoader throughput (PIL pipeline) if the data exist.
TinyImageNet without its fine-tuned base: the 200-way head is timed with pretrained
weights + a fresh head (timing does not depend on the weights); recorded as a note.

Cost model of --estimate (seconds; per-image rates from the calibration):
  clean      n * fwd
  fgsm       n * (2 fwd + fgsm_attack)
  pgd-K      n * (2 fwd + K * pgd_step)            (pgd_step = measured PGD time / steps)
  patch-S    n * (2 fwd + S * patch_step)
  combined   n * (2 fwd + fgsm_attack + K * pgd_step + S * patch_step)
  transfer   n * (K * pgd_step[source] + 2 fwd per evaluated model)
  + model loads; eval loop time = max(GPU time, n / eval-loader rate).
  train      (E epochs) * [ steps * step_time(dequant|frozen) (+ teacher fwd for atkd)
             (+ (K-1) adversary fwd+bwd on the adv half for --train-attack pgd) ]
             + (E + 1) holdout evals of n_h * (3 fwd + (1 + K_h) fwd+bwd)   (recipe holdout)
             train time per epoch = max(GPU time, n_train / train-loader rate).
  Other commands are listed as UNESTIMATED. Per-GPU wall-clock assumes the
  run_queue sharding (job i -> shard i % shards) and ignores cross-shard waits.
All numbers printed are estimates from measured rates, labelled as such.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shlex
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from utils import results_io as rio  # noqa: E402
from utils.model_io import canonical_dataset, resolve_results_root  # noqa: E402

BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"
REVISION_CONFIG = REPO_ROOT / "configs" / "revision.yaml"
SHORT = {"imagenette": "imagenette", "tiny-imagenet": "tiny"}


# ── timing helpers ────────────────────────────────────────────────────────────

def _sync() -> None:
    import torch

    torch.cuda.synchronize()


def _timed(fn, warmup: int, iters: int) -> float:
    """Seconds per call of fn() after `warmup` untimed calls."""
    for _ in range(warmup):
        fn()
    _sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync()
    return (time.perf_counter() - t0) / max(1, iters)


def _batches(n: int, bs: int) -> list[int]:
    return [min(bs, n - i) for i in range(0, n, bs)]


def synthetic(cfg: dict, n: int, num_classes_labels: list[int]):
    """(normalised images in pixel range [0,1], labels) on CUDA, seeded."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(0)
    pix = torch.rand(n, 3, cfg["dataset"]["image_size"], cfg["dataset"]["image_size"], generator=g)
    mean = torch.tensor(cfg["dataset"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["dataset"]["std"]).view(1, 3, 1, 1)
    lab = torch.tensor(num_classes_labels, dtype=torch.long)
    y = lab[torch.randint(0, len(lab), (n,), generator=g)]
    return ((pix - mean) / std).cuda(), y.cuda()


def legacy_trainable(model, n_blocks: int) -> int:
    """July rule (defenses/adversarial_training.py:_freeze_backbone): float params of the
    last n blocks and of every name containing 'head' train; everything else frozen."""
    import torch

    n_total = len(model.blocks)
    keep = tuple(f"blocks.{i}." for i in range(n_total - n_blocks, n_total))
    n = 0
    for name, p in model.named_parameters():
        ok = (name.startswith(keep) or "head" in name) and p.dtype in (torch.float32, torch.float16, torch.bfloat16)
        p.requires_grad_(ok)
        n += p.numel() if ok else 0
    return n


def dequant_trainable(model, n_blocks: int) -> int:
    """After dequantize_last_blocks: every param of the last n blocks + head trains."""
    n_total = len(model.blocks)
    keep = tuple(f"blocks.{i}." for i in range(n_total - n_blocks, n_total))
    n = 0
    for name, p in model.named_parameters():
        ok = name.startswith(keep) or name.startswith("head")
        ok = ok and p.is_floating_point()
        p.requires_grad_(ok)
        n += p.numel() if ok else 0
    return n


def train_step_fn(model, x, y, step: float):
    """Closure: one AT step (FGSM on the second half, then update on the batch)."""
    import torch
    import torch.nn.functional as F

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-12, weight_decay=0.0)  # timing only; lr ~ 0 keeps weights
    h = x.shape[0] // 2

    def _step() -> None:
        model.train()
        xa = x[h:].detach().clone().requires_grad_(True)
        loss = F.cross_entropy(model(xa).float(), y[h:])
        (g,) = torch.autograd.grad(loss, xa)
        xb = torch.cat([x[:h], (xa + step * g.sign()).detach()])
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(xb).float(), y).backward()
        opt.step()

    return _step


def time_attack(build, x_all, y_all, bs: int) -> float:
    """Total seconds to attack x_all in batches of bs (one seeded call per batch)."""
    import torch

    t = 0.0
    i = 0
    for b, n in enumerate(_batches(x_all.shape[0], bs)):
        x, y = x_all[i:i + n], y_all[i:i + n]
        i += n
        torch.manual_seed(b)
        _sync()
        t0 = time.perf_counter()
        adv = build(x, y)
        _sync()
        t += time.perf_counter() - t0
        del adv
    return t


def loader_rate(cfg: dict, train: bool, bs: int, nw: int, n_batches: int) -> dict | None:
    """Images/s of the PIL DataLoader (eval or train transform), or None if no data."""
    from torch.utils.data import DataLoader, Subset
    from models.loader import resolve_data_path
    from utils.datasets import build_eval_transform, build_remapped_folder, build_train_transform

    key = "train_dir" if train else "val_dir"
    root = resolve_data_path(REPO_ROOT, cfg["dataset"][key])
    if not root.is_dir():
        return None
    tf = build_train_transform(cfg) if train else build_eval_transform(cfg)
    ds = build_remapped_folder(cfg["dataset"][key], tf, cfg)
    import torch

    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[: n_batches * bs].tolist()
    ld = DataLoader(Subset(ds, idx), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    t0 = time.perf_counter()
    n = 0
    for xb, _ in ld:
        n += xb.shape[0]
    dt = time.perf_counter() - t0
    return {"images": n, "seconds": round(dt, 3), "images_per_s": round(n / dt, 2) if dt else None,
            "num_workers": nw, "batch_size": bs, "transform": "train" if train else "eval"}


# ── calibration ───────────────────────────────────────────────────────────────

def calibrate_one(ds: str, prec: str, cfg: dict, rev: dict, args, sizes: dict) -> dict:
    """All timings for one (dataset, precision)."""
    import torch
    import torch.nn.functional as F
    import attacks.fgsm as fgsm_mod
    import attacks.patch as patch_mod
    import attacks.pgd as pgd_mod
    from models.loader import count_params, dequantize_last_blocks, load_model
    from utils.eval_core import wrap_logits

    out: dict = {"dataset": ds, "precision": prec, "ok": False, "notes": []}
    bs_eval = int(rev["eval"]["batch_size"])
    bs_train = int(cfg["defense"]["batch_size"])
    nblk = int(rev["recipes"]["paper"]["num_trainable_blocks"])
    if ds == "imagenette":
        from utils.metrics_v2 import imagenette_imagenet_indices

        labels = imagenette_imagenet_indices()
    else:
        labels = list(range(int(cfg["dataset"]["num_classes"])))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = load_model(args.model, prec, cfg, device="cuda")
    out["load_s"] = round(time.perf_counter() - t0, 3)
    out["counts"] = count_params(model)
    m = wrap_logits(model)
    W, I = sizes["warmup"], sizes["iters"]

    x, y = synthetic(cfg, bs_eval, labels)

    def _fwd() -> None:
        with torch.no_grad():
            m(x)

    xg = x.detach().clone().requires_grad_(True)

    def _fb() -> None:
        loss = F.cross_entropy(m(xg).float(), y)
        torch.autograd.grad(loss, xg)

    try:
        out["fwd_img_s"] = round(bs_eval / _timed(_fwd, W, I), 2)
        out["fwd_bwd_img_s"] = round(bs_eval / _timed(_fb, W, I), 2)
        out["eval_batch"] = bs_eval
        out["batch_gt16_ok"] = True
    except RuntimeError as exc:
        out["batch_gt16_ok"] = False
        out["notes"].append(f"eval-batch {bs_eval} forward/backward failed: {exc!r}")
        raise
    del xg

    acfg = copy.deepcopy(cfg)
    acfg["pgd"]["steps"] = sizes["pgd_steps"]
    acfg["patch"]["steps"] = sizes["patch_steps"]
    xa, ya = synthetic(cfg, sizes["n_pgd"], labels)
    pgd = pgd_mod.build_attack(m, acfg)
    t = time_attack(pgd, xa, ya, bs_eval)
    out["pgd"] = {"images": sizes["n_pgd"], "steps": sizes["pgd_steps"], "seconds": round(t, 3)}
    out["pgd_step_s_per_img"] = t / (sizes["n_pgd"] * sizes["pgd_steps"])
    xf, yf = synthetic(cfg, sizes["n_fgsm"], labels)
    t = time_attack(fgsm_mod.build_attack(m, acfg), xf, yf, bs_eval)
    out["fgsm"] = {"images": sizes["n_fgsm"], "seconds": round(t, 3)}
    out["fgsm_s_per_img"] = t / sizes["n_fgsm"]
    xp, yp = synthetic(cfg, sizes["n_patch"], labels)
    t = time_attack(patch_mod.build_attack(m, acfg), xp, yp, bs_eval)
    out["patch"] = {"images": sizes["n_patch"], "steps": sizes["patch_steps"], "seconds": round(t, 3)}
    out["patch_step_s_per_img"] = t / (sizes["n_patch"] * sizes["patch_steps"])
    del xa, ya, xf, yf, xp, yp, pgd

    xt, yt = synthetic(cfg, bs_train, labels)
    step = float(cfg["defense"]["at_eps"]) / float(cfg["dataset"]["std"][0])
    out["train"] = {"batch_size": bs_train, "n_blocks": nblk}
    n_fr = legacy_trainable(model, nblk)
    st = _timed(train_step_fn(model, xt, yt, step), sizes["train_warmup"], sizes["train_iters"])
    out["train"]["frozen"] = {"step_s": round(st, 4), "trainable": n_fr}
    rep = dequantize_last_blocks(model, n_blocks=nblk, include_head=True)
    n_dq = dequant_trainable(model, nblk)
    st = _timed(train_step_fn(model, xt, yt, step), sizes["train_warmup"], sizes["train_iters"])
    out["train"]["dequant"] = {"step_s": round(st, 4), "trainable": n_dq, "n_replaced": rep.get("n_replaced")}
    model.eval()
    out["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    out["ok"] = True
    del m, model, xt, yt, x, y
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_calibration(args, rev: dict, root: Path) -> Path:
    """Measure everything; write <root>/_calibration/calibration.json (merged per key)."""
    import torch
    from utils.exp_config import config_for_dataset
    from utils.seeding import set_eval_determinism

    if not torch.cuda.is_available():
        raise SystemExit("[calibrate] CUDA not available; calibration must run on the Kaggle GPU")
    det = set_eval_determinism(False)
    sm = rev.get("smoke") or {}
    sizes = ({"warmup": 1, "iters": 2, "train_warmup": 1, "train_iters": 2, "n_pgd": int(sm.get("n_images", 32)),
              "pgd_steps": int(sm.get("pgd_steps", 2)), "n_fgsm": int(sm.get("n_images", 32)),
              "n_patch": int(sm.get("n_images", 32)), "patch_steps": int(sm.get("patch_steps", 5)),
              "loader_batches": 2}
             if args.smoke else
             {"warmup": 3, "iters": 10, "train_warmup": 3, "train_iters": 10, "n_pgd": 200, "pgd_steps": 20,
              "n_fgsm": 200, "n_patch": 64, "patch_steps": 150, "loader_batches": 10})
    out_path = Path(args.calibration) if args.calibration else root / "_calibration" / "calibration.json"
    calib: dict = {}
    if out_path.is_file():
        try:
            calib = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            calib = {}
    calib.setdefault("models", {})
    calib.setdefault("loaders", {})
    calib.update({"schema": "advc_calibration_v1", "updated_utc": rio.utc_now(), "env_info": rio.env_info(),
                  "determinism": det, "smoke": bool(args.smoke), "sizes": sizes,
                  "definition": "GPU-only timings on synthetic in-range batches; seconds; img/s = images/second"})
    for dname in args.datasets:
        ds = canonical_dataset(dname)
        cfg = config_for_dataset(str(BASE_CONFIG), ds)
        note = None
        if cfg["dataset"].get("finetuned_base"):
            from models.loader import _resolve_finetuned_path

            try:
                _resolve_finetuned_path(cfg)
            except FileNotFoundError:
                cfg = copy.deepcopy(cfg)
                cfg["dataset"].pop("finetuned_base", None)
                note = "fine-tuned base not found: timed with pretrained weights + fresh 200-way head"
                print(f"[calibrate] {ds}: {note}", flush=True)
        if not args.no_loader:
            nw = int(cfg["eval"]["num_workers"])
            try:
                calib["loaders"][SHORT[ds]] = {
                    "eval": loader_rate(cfg, False, int(rev["eval"]["batch_size"]), nw, sizes["loader_batches"]),
                    "train": loader_rate(cfg, True, int(cfg["defense"]["batch_size"]), nw, sizes["loader_batches"]),
                }
                print(f"[calibrate] {ds} loaders: {calib['loaders'][SHORT[ds]]}", flush=True)
            except Exception as exc:
                calib["loaders"][SHORT[ds]] = {"error": f"{type(exc).__name__}: {exc}"}
        for prec in args.precisions:
            print(f"[calibrate] {ds} {prec} ...", flush=True)
            try:
                r = calibrate_one(ds, prec, cfg, rev, args, sizes)
            except Exception as exc:
                import traceback

                r = {"dataset": ds, "precision": prec, "ok": False,
                     "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
                print(r["traceback"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            if note:
                r.setdefault("notes", []).append(note)
            calib["models"].setdefault(SHORT[ds], {})[prec] = r
            rio.write_json_atomic(out_path, calib)
            if r.get("ok"):
                print(f"[calibrate] {ds} {prec}: fwd {r['fwd_img_s']} img/s, fwd+bwd {r['fwd_bwd_img_s']} img/s, "
                      f"PGD step {r['pgd_step_s_per_img'] * 1e3:.2f} ms/img, patch step "
                      f"{r['patch_step_s_per_img'] * 1e3:.2f} ms/img, train step frozen "
                      f"{r['train']['frozen']['step_s']:.3f}s / dequant {r['train']['dequant']['step_s']:.3f}s, "
                      f"load {r['load_s']:.1f}s, peak {r['peak_mem_gb']} GB", flush=True)
    print(f"[calibrate] wrote {out_path}", flush=True)
    return out_path


# ── estimation ────────────────────────────────────────────────────────────────

class Estimator:
    """Cost model over calibration.json (see module docstring)."""

    def __init__(self, calib: dict, rev: dict) -> None:
        from utils.exp_config import config_for_dataset

        self.c = calib
        self.rev = rev
        self.cfgs = {SHORT[d]: config_for_dataset(str(BASE_CONFIG), d) for d in ("imagenette", "tiny-imagenet")}

    def entry(self, ds: str, prec: str) -> dict:
        e = (self.c.get("models", {}).get(ds) or {}).get(prec)
        if not e or not e.get("ok"):
            raise KeyError(f"no calibration for {ds}/{prec}")
        return e

    def loader(self, ds: str, kind: str) -> float | None:
        v = ((self.c.get("loaders") or {}).get(ds) or {}).get(kind) or {}
        return v.get("images_per_s")

    def n_images(self, ds: str, attack: str, subset, smoke: bool) -> int:
        if smoke:
            return int(self.rev["smoke"]["n_images"])
        full_ds = "tiny-imagenet" if ds == "tiny" else ds
        if subset is None:
            subset = (self.rev["eval"]["subsets"].get(full_ds) or {}).get(attack, "full")
        if str(subset).lower() == "full":
            return int(self.cfgs[ds]["dataset"]["val_subset_size"])
        return int(subset)

    def eval_job(self, toks: list[str]) -> dict:
        import evaluate as ev

        a = ev.build_parser().parse_args(toks)
        ds = SHORT[canonical_dataset(a.dataset)]
        cfg = self.cfgs[ds]
        smoke = bool(a.smoke)
        K = a.steps or (int(self.rev["smoke"]["pgd_steps"]) if smoke else int(cfg["pgd"]["steps"]))
        S = a.patch_steps or (int(self.rev["smoke"]["patch_steps"]) if smoke else int(cfg["patch"]["steps"]))
        n = self.n_images(ds, a.attack, a.subset, smoke)
        notes = []
        if a.attack == "transfer":
            src = self.entry(ds, a.source_precision)
            precs = [a.precision] if a.precision else []
            if a.targets:
                try:
                    import yaml

                    tl = yaml.safe_load(Path(os.path.expandvars(a.targets)).read_text(encoding="utf-8"))
                    tl = tl.get("targets") if isinstance(tl, dict) else tl
                    precs = [t["precision"] for t in tl]
                except Exception as exc:
                    notes.append(f"targets file unreadable ({exc!r}); assumed 3 targets at the source precision")
                    precs = [a.source_precision] * 3
            evals = [self.entry(ds, p) for p in precs] + [src]
            per = K * src["pgd_step_s_per_img"] + sum(2.0 / e["fwd_img_s"] for e in evals)
            loads = sum(e["load_s"] for e in evals)
        else:
            e = self.entry(ds, a.precision)
            f2 = 2.0 / e["fwd_img_s"]
            per = {"clean": 1.0 / e["fwd_img_s"], "fgsm": f2 + e["fgsm_s_per_img"],
                   "pgd": f2 + K * e["pgd_step_s_per_img"], "patch": f2 + S * e["patch_step_s_per_img"],
                   "combined": f2 + e["fgsm_s_per_img"] + K * e["pgd_step_s_per_img"]
                   + S * e["patch_step_s_per_img"]}[a.attack]
            loads = e["load_s"]
        gpu = n * per
        lr = self.loader(ds, "eval")
        io = n / lr if lr else 0.0
        return {"kind": f"eval/{a.attack}", "dataset": ds, "n": n, "seconds": max(gpu, io) + loads,
                "gpu_seconds": gpu, "loader_seconds": io, "notes": notes}

    def train_job(self, toks: list[str]) -> dict:
        """scripts/train_defense.py job, parsed with its own argparse parser."""
        import train_defense as td

        a = td.build_parser().parse_args(toks)
        ds = SHORT[canonical_dataset(a.dataset)]
        cfg = self.cfgs[ds]
        recipe = (self.rev.get("recipes") or {}).get(a.recipe)
        if recipe is None:
            raise KeyError(f"unknown recipe {a.recipe}")
        smoke = bool(a.smoke)
        e = self.entry(ds, a.precision)
        dq = bool(recipe.get("dequantize_last_blocks")) if a.dequantize is None else bool(a.dequantize)
        step = e["train"]["dequant" if dq else "frozen"]["step_s"]
        bs = int(e["train"]["batch_size"])
        attack = a.train_attack or recipe.get("train_attack")
        if attack == "pgd":
            K = int(a.pgd_steps or self.rev["pgd_at"]["steps"])
            step += (K - 1) * (bs / 2) / e["fwd_bwd_img_s"]
        if a.defense == "atkd":  # teacher forward on the whole batch (timed as an fp32 forward)
            step += bs / self.entry(ds, "fp32")["fwd_img_s"]
        E = int(self.rev["smoke"]["epochs"]) if smoke else int(cfg["defense"]["epochs"])
        if a.holdout is not None:
            n_h = int(a.holdout)
        elif smoke:
            n_h = int(self.rev["smoke"]["holdout"]) if recipe.get("holdout") else 0
        else:
            n_h = int(self.rev["holdout"]["n"]) if recipe.get("holdout") else 0
        every = (n_h > 0) if a.eval_every_epoch is None else bool(a.eval_every_epoch)
        n_evals = (E + 1 if every else 2) if n_h > 0 else 0
        Kh = int(self.rev["smoke"]["pgd_steps"]) if smoke else int(self.rev["holdout"]["pgd_steps"])
        n_train = int(self.rev["smoke"]["train_images"]) if smoke else int(cfg["dataset"]["train_subset_size"]) - n_h
        steps = -(-n_train // bs)
        gpu_epoch = steps * step
        tl = self.loader(ds, "train")
        epoch = max(gpu_epoch, n_train / tl if tl else 0.0)
        h_eval = n_h * (3.0 / e["fwd_img_s"] + (1 + Kh) / e["fwd_bwd_img_s"])
        loads = e["load_s"] + (self.entry(ds, "fp32")["load_s"] if a.defense == "atkd" else 0.0)
        total = E * epoch + n_evals * h_eval + loads
        return {"kind": f"train/{a.defense}/{a.recipe}", "dataset": ds, "n": n_train, "seconds": total,
                "gpu_seconds": E * gpu_epoch + n_evals * h_eval,
                "loader_seconds": E * (n_train / tl if tl else 0.0),
                "notes": [f"{E} ep x {steps} steps x {step:.3f}s ({'dequant' if dq else 'frozen'}, {attack}); "
                          f"{n_evals} holdout evals of {n_h}"]}

    def job(self, cmd: str) -> dict:
        name = None
        try:
            toks = shlex.split(cmd)
            script = next((t for t in toks if t.endswith(".py")), None)
            rest = toks[toks.index(script) + 1:] if script else []
            name = Path(script).name if script else None
            if name == "evaluate.py":
                return self.eval_job(rest)
            if name == "train_defense.py":
                return self.train_job(rest)
        except (Exception, SystemExit) as exc:   # any unparsable line is UNESTIMATED, never a crash
            return {"kind": f"UNESTIMATED ({name})", "seconds": None, "notes": [f"{type(exc).__name__}: {exc}"]}
        return {"kind": f"UNESTIMATED ({name})", "seconds": None, "notes": ["no cost model for this script"]}


def run_estimate(args, rev: dict, root: Path) -> int:
    """Print per-job, per-tier and per-shard estimates; write estimate JSON."""
    from run_queue import parse_queue

    cpath = Path(args.calibration) if args.calibration else root / "_calibration" / "calibration.json"
    if not cpath.is_file():
        raise SystemExit(f"[estimate] calibration not found: {cpath} (run calibrate_time.py on the GPU first)")
    calib = json.loads(cpath.read_text(encoding="utf-8"))
    if calib.get("smoke"):
        print("[estimate] WARNING: calibration.json comes from a --smoke run (few iterations); "
              "estimates are rough", flush=True)
    est = Estimator(calib, rev)
    report: dict = {"calibration": str(cpath), "shards": args.shards, "tiers": {}}
    grand = 0.0
    for q in args.estimate:
        qp = Path(q) if Path(q).exists() else REPO_ROOT / q
        jobs = parse_queue(qp)
        rows = []
        shard_s = [0.0] * args.shards
        unest = 0
        for j in jobs:
            r = est.job(j["cmd"])
            r.update(index=j["index"], id=j["id"], shard=j["index"] % args.shards)
            rows.append(r)
            if r["seconds"] is None:
                unest += 1
            else:
                shard_s[r["shard"]] += r["seconds"]
        total = sum(shard_s)
        grand += total
        print(f"\n=== {qp.name}: {len(jobs)} jobs (ESTIMATES from {cpath.name}) ===")
        print(f"{'idx':>4} {'shard':>5} {'id':<30} {'kind':<26} {'n':>7} {'hours':>7}  notes")
        for r in rows:
            h = "-" if r["seconds"] is None else f"{r['seconds'] / 3600:.2f}"
            print(f"{r['index']:>4} {r['shard']:>5} {r['id'][:30]:<30} {r['kind'][:26]:<26} "
                  f"{str(r.get('n', '-')):>7} {h:>7}  {'; '.join(r.get('notes') or [])[:90]}")
        print(f"  total GPU-hours (sum over jobs): {total / 3600:.2f} h; unestimated jobs: {unest}")
        print("  per-GPU wall-clock with %d shards: %s  -> session wall ~ %.2f h (max)"
              % (args.shards, ", ".join(f"shard {i}: {s / 3600:.2f} h" for i, s in enumerate(shard_s)),
                 max(shard_s) / 3600 if shard_s else 0.0))
        report["tiers"][qp.name] = {"jobs": rows, "total_gpu_h": total / 3600, "unestimated": unest,
                                    "per_shard_h": [s / 3600 for s in shard_s]}
    print(f"\nALL TIERS: {grand / 3600:.2f} GPU-hours (estimate)")
    out = root / "_calibration" / f"estimate_{'_'.join(Path(q).stem for q in args.estimate)}.json"
    rio.write_json_atomic(out, report)
    print(f"[estimate] wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Calibrate and/or estimate."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="imagenette,tiny")
    ap.add_argument("--precisions", default="fp32,int8,int4")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-loader", action="store_true", help="skip the DataLoader throughput check")
    ap.add_argument("--gpu", type=int, default=None, help="sets CUDA_VISIBLE_DEVICES if unset")
    ap.add_argument("--out", default=None, help="results root")
    ap.add_argument("--calibration", default=None, help="calibration.json path (default <root>/_calibration/)")
    ap.add_argument("--estimate", nargs="+", default=None, metavar="QUEUE")
    ap.add_argument("--calibrate", action="store_true", help="with --estimate: also re-calibrate first")
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--model", default="deit_small")
    args = ap.parse_args(argv)
    if args.gpu is not None and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    args.datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    args.precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    if args.shards < 1:
        raise SystemExit("--shards must be >= 1")
    import yaml

    rev = yaml.safe_load(REVISION_CONFIG.read_text(encoding="utf-8"))
    root = Path(args.out).expanduser().resolve() if args.out else resolve_results_root()
    if not args.estimate or args.calibrate:
        run_calibration(args, rev, root)
    if args.estimate:
        return run_estimate(args, rev, root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
