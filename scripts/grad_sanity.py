#!/usr/bin/env python
"""
scripts/grad_sanity.py — E4: gradient-masking sanity checks for quantized DeiT-S.

Subcommands (each writes <root>/<exp_id>/<run_name>/metrics.json + an .npz):

  cosine   (E4a, exp_id E4a_cosine, grads.npz)
      Input gradient of CE(logits.float(), y) for the bitsandbytes model
      (INT8 Linear8bitLt / INT4 NF4, undefended or defended mixed) and for
      models.loader.build_fakequant_twin(model): an fp32 copy holding the SAME
      dequantised weights, so the only differences are the bnb kernels (fp16
      compute, INT8 activation quantisation). Per image: cosine similarity of
      the flattened gradients, sign agreement, fraction of exactly-zero entries,
      fraction of NaN/Inf entries, L2 norms, CE, top-1 of both models.
      Gradients are taken w.r.t. the PIXEL-space input (grad wrt the normalised
      input divided by std, the space the attacks step in), with reduction="sum"
      so each image's gradient is that of its own CE (DeiT-S has no BatchNorm and
      bnb INT8 quantises activations per token row, so images do not interact).
      Images: first revision.yaml grad_sanity.n_cosine of the legacy permutation.

  pgdloss  (E4b, exp_id E4b_pgdloss, losses.npz)
      attacks.pgd_logged.pgd_logged(log_loss=True) with base.yaml pgd.{eps,alpha,steps}
      on the first grad_sanity.n_pgd_loss images; per-step per-image CE
      [steps+1, N]. A step is "decreasing" when CE drops by more than
      MONO_REL_TOL × |CE| (relative). Sign-gradient PGD with projection need not
      be monotone, so the count of decreasing steps is reported, not only a flag.
      Per-batch seed = utils.seeding.per_batch_seed(attack_seed, b), as evaluate.py.

  logits   (E4d, exp_id E4d_logits)
      Undefended FP32 vs --precision (int8 default) on the first
      grad_sanity.n_logit_compare images: max / mean |Δlogit|, top-1 agreement,
      KL(p_FP32 ‖ p_Q), clean accuracy of both with the same (remapped) labels
      (and the Imagenette 10-logit rule), plus a dtype / autocast trace: a
      forward hook on every module records the first input's dtype, the output
      dtype and torch.is_autocast_enabled() during the first batch; summarised
      per stage (blocks.<i> collapsed to blocks.*).

  Transfer (E4c) is scripts/evaluate.py --attack transfer; tables in make_tables.py.

The image list is scripts/evaluate.py:build_data (legacy permutation of
experiments/eval_phase1.py:109-112), so subset sha256 values are comparable
with evaluation runs. Models load through scripts/evaluate.py:load_one
(utils/model_io.py), i.e. exactly as evaluated.

    python scripts/grad_sanity.py cosine  --dataset tiny --precision int8
    python scripts/grad_sanity.py cosine  --dataset tiny --precision int4 --defense at --ckpt <ckpt>
    python scripts/grad_sanity.py pgdloss --dataset imagenette --precision int4
    python scripts/grad_sanity.py logits  --dataset imagenette --precision int8
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from utils import results_io as rio  # noqa: E402
from utils.model_io import canonical_dataset, resolve_results_root  # noqa: E402
from utils.results_index import EXP, GRADS_FILE, LOSSES_FILE  # noqa: E402

BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"
REVISION_CONFIG = REPO_ROOT / "configs" / "revision.yaml"
MONO_REL_TOL = 1e-6   # E4b spec: relative tolerance for "non-decreasing"
DEFAULT_EXP = {"cosine": EXP["E4a"], "pgdloss": EXP["E4b"], "logits": EXP["E4d"]}
N_KEY = {"cosine": "n_cosine", "pgdloss": "n_pgd_loss", "logits": "n_logit_compare"}


def setup_gpu(gpu: int | None) -> dict:
    """Set CUDA_VISIBLE_DEVICES before torch is imported (same rule as scripts/evaluate.py)."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    note = None
    if gpu is not None:
        if env is None or env.strip() == "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        elif env.strip() != str(gpu):
            note = f"CUDA_VISIBLE_DEVICES={env!r} already set; --gpu {gpu} ignored"
            print(f"[grad_sanity] WARNING: {note}", flush=True)
    return {"gpu_arg": gpu, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "note": note}


def load_evaluate_module():
    """Import scripts/evaluate.py (single data/model loading path)."""
    spec = importlib.util.spec_from_file_location("advc_evaluate", REPO_ROOT / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def build_parser() -> argparse.ArgumentParser:
    """CLI with one subparser per check."""
    ap = argparse.ArgumentParser(description="E4 gradient sanity checks (GPU).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("cosine", "pgdloss", "logits"):
        p = sub.add_parser(cmd)
        p.add_argument("--dataset", required=True, choices=["imagenette", "tiny", "tiny-imagenet"])
        p.add_argument("--precision", required=True if cmd != "logits" else False,
                       default=None if cmd != "logits" else "int8", choices=["fp32", "int8", "int4"])
        if cmd != "logits":
            p.add_argument("--defense", default="none", help="none | at | atkd | <tag>")
            p.add_argument("--ckpt", default=None, help="defended checkpoint file or its run dir")
            p.add_argument("--ckpt-format", default="auto", choices=["auto", "slim", "legacy"])
        if cmd == "pgdloss":
            p.add_argument("--on-twin", action="store_true",
                           help="run PGD on the fp32 fake-quant twin instead of the bnb model")
        p.add_argument("--exp-id", default=DEFAULT_EXP[cmd])
        p.add_argument("--run-name", default=None)
        p.add_argument("--batch-size", type=int, default=None, help="default revision.yaml eval.batch_size")
        p.add_argument("--data-seed", type=int, default=None)
        p.add_argument("--attack-seed", type=int, default=None)
        p.add_argument("--gpu", type=int, default=None)
        p.add_argument("--out", default=None)
        p.add_argument("--smoke", action="store_true", help="n = min(n, revision.yaml smoke.n_images); "
                                                            "pgd steps = smoke.pgd_steps")
        p.add_argument("--force", action="store_true")
        p.add_argument("--model", default="deit_small")
        p.add_argument("--base-config", default=str(BASE_CONFIG))
        p.add_argument("--revision-config", default=str(REVISION_CONFIG))
    return ap


# ── helpers ───────────────────────────────────────────────────────────────────

def _summ(a) -> dict:
    """median / mean / min / p05 / max over finite values, with counts."""
    import numpy as np

    a = np.asarray(a, dtype=np.float64).reshape(-1)
    f = a[np.isfinite(a)]
    if f.size == 0:
        return {"n": int(a.size), "n_finite": 0, "median": None, "mean": None, "min": None,
                "p05": None, "max": None}
    return {"n": int(a.size), "n_finite": int(f.size), "median": float(np.median(f)),
            "mean": float(f.mean()), "min": float(f.min()), "p05": float(np.percentile(f, 5)),
            "max": float(f.max())}


def _write_npz(rd: Path, name: str, **arrays: Any) -> Path:
    """Atomic np.savez_compressed to <rd>/<name>."""
    import numpy as np

    rd.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=name + ".", suffix=".tmp", dir=str(rd))
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **{k: np.asarray(v) for k, v in arrays.items() if v is not None})
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, str(rd / name))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return rd / name


def _data(ev, cfg: dict, ds: str, n: int, data_seed: int):
    """(dataset, indices, labels, subset info) = first n of the legacy permutation."""
    spec = {"eval_cache": None, "data_seed": int(data_seed), "smoke": False, "smoke_n": n,
            "subset": int(n), "dataset": ds}
    return ev.build_data(cfg, spec)


def _loader(dset, idx: list[int], bs: int, nw: int):
    """Ordered DataLoader over the subset."""
    from torch.utils.data import DataLoader, Subset

    return DataLoader(Subset(dset, idx), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)


def _ckpt_arg(args: argparse.Namespace) -> str | None:
    """--ckpt resolved ('none' → None; a run dir → its ckpt_last.pt)."""
    c = getattr(args, "ckpt", None)
    if c in (None, "", "none"):
        return None
    return str(Path(c) / "ckpt_last.pt") if Path(c).is_dir() else c


def input_grad(model, x, y, std):
    """Pixel-space input gradient of sum-reduced CE on float32 logits.

    Returns (grad [B, D] float64, per-image CE [B], logits [B, C] float32)."""
    import torch
    import torch.nn.functional as F

    xx = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = model(xx).float()
        ce = F.cross_entropy(logits, y, reduction="none")
        (g,) = torch.autograd.grad(ce.sum(), xx)
    g = (g / std).detach().double().flatten(1)
    return g, ce.detach(), logits.detach()


# ── cosine (E4a) ──────────────────────────────────────────────────────────────

def run_cosine(args, cfg, rev, ev, ds, n, data_seed, attack_seed, bs, nw, rd) -> dict:
    """E4a measurement; writes grads.npz and returns the metrics block."""
    import numpy as np
    import torch
    from models.loader import build_fakequant_twin

    if args.precision == "fp32":
        raise SystemExit("cosine compares a bnb model with its fp32 twin: use --precision int8|int4")
    ckpt = _ckpt_arg(args)
    model, info = ev.load_one(ev._target(args.precision, args.defense, ckpt, args.ckpt_format, "target"),
                              cfg, {"dataset": ds, "model": args.model})
    twin = build_fakequant_twin(model).eval()
    n_bnb_twin = sum(1 for m in twin.modules() if type(m).__name__ in ("Linear8bitLt", "Linear4bit"))
    if n_bnb_twin:
        raise RuntimeError(f"fake-quant twin still holds {n_bnb_twin} bnb layers")
    dset, idx, labels, sub = _data(ev, cfg, ds, n, data_seed)
    std = torch.tensor(cfg["dataset"]["std"], dtype=torch.float32).view(1, -1, 1, 1).cuda()
    keys = ("cos", "sign_agree", "zero_frac_q", "zero_frac_t", "nonfinite_frac_q", "nonfinite_frac_t",
            "norm_q", "norm_t", "loss_q", "loss_t", "pred_q", "pred_t", "max_abs_logit_diff")
    acc: dict[str, list] = {k: [] for k in keys}
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        def tqdm(it, **_k):  # type: ignore[no-redef]
            return it
    for x, y in tqdm(_loader(dset, idx, bs, nw), desc="cosine"):
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        gq, lq, zq = input_grad(model, x, y, std)
        gt, lt, zt = input_grad(twin, x, y, std)
        fin_q, fin_t = torch.isfinite(gq), torch.isfinite(gt)
        nq, nt = gq.norm(dim=1), gt.norm(dim=1)
        cos = (gq * gt).sum(1) / (nq * nt)
        acc["cos"].append(cos)
        acc["sign_agree"].append((torch.sign(gq) == torch.sign(gt)).double().mean(1))
        acc["zero_frac_q"].append((gq == 0).double().mean(1))
        acc["zero_frac_t"].append((gt == 0).double().mean(1))
        acc["nonfinite_frac_q"].append((~fin_q).double().mean(1))
        acc["nonfinite_frac_t"].append((~fin_t).double().mean(1))
        acc["norm_q"].append(nq)
        acc["norm_t"].append(nt)
        acc["loss_q"].append(lq.double())
        acc["loss_t"].append(lt.double())
        acc["pred_q"].append(zq.argmax(1))
        acc["pred_t"].append(zt.argmax(1))
        acc["max_abs_logit_diff"].append((zq - zt).abs().amax(1).double())
        del gq, gt
    arr = {k: torch.cat(v).cpu().numpy() for k, v in acc.items()}
    lab = np.asarray(labels, dtype=np.int64)
    _write_npz(rd, GRADS_FILE, indices=np.asarray(idx, dtype=np.int64), labels=lab, **arr)
    summary = {k: _summ(arr[k]) for k in keys if not k.startswith("pred_")}
    summary["top1_agree"] = float(np.mean(arr["pred_q"] == arr["pred_t"]))
    summary["clean_acc_q"] = float(np.mean(arr["pred_q"] == lab))
    summary["clean_acc_t"] = float(np.mean(arr["pred_t"] == lab))
    summary["n_cos_nan"] = int(np.sum(~np.isfinite(arr["cos"])))
    print(f"[grad_sanity] cosine median={summary['cos']['median']} p05={summary['cos']['p05']} "
          f"zero_q={summary['zero_frac_q']['mean']} top1_agree={summary['top1_agree']}", flush=True)
    return {"summary": summary, "subset": sub, "checkpoint": info["checkpoint"],
            "model_counts": info["counts"], "defense": args.defense, "precision": args.precision,
            "gradient": {"wrt": "pixel-space input (grad wrt normalised input / std)",
                         "loss": "cross_entropy(logits.float(), y, reduction='sum')",
                         "twin": "models.loader.build_fakequant_twin (fp32, dequantised weights)"}}


# ── pgdloss (E4b) ─────────────────────────────────────────────────────────────

def run_pgdloss(args, cfg, rev, ev, ds, n, data_seed, attack_seed, bs, nw, rd) -> dict:
    """E4b measurement; writes losses.npz and returns the metrics block."""
    import numpy as np
    import torch
    from attacks.pgd_logged import pgd_logged
    from models.loader import build_fakequant_twin
    from utils.seeding import per_batch_seed

    ckpt = _ckpt_arg(args)
    model, info = ev.load_one(ev._target(args.precision, args.defense, ckpt, args.ckpt_format, "target"),
                              cfg, {"dataset": ds, "model": args.model})
    if args.on_twin:
        model = build_fakequant_twin(model).eval()
    p = cfg["pgd"]
    eps, alpha = float(p["eps"]), float(p["alpha"])
    steps = int(rev["smoke"]["pgd_steps"]) if args.smoke else int(p["steps"])
    mean, std = list(cfg["dataset"]["mean"]), list(cfg["dataset"]["std"])
    dset, idx, labels, sub = _data(ev, cfg, ds, n, data_seed)
    losses, adv_pred, clean_pred = [], [], []
    for b, (x, y) in enumerate(_loader(dset, idx, bs, nw)):
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with torch.no_grad():
            clean_pred.append(model(x).float().argmax(1).cpu())
        s = per_batch_seed(attack_seed, b)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        adv, L = pgd_logged(model, x, y, eps, alpha, steps, mean, std, random_start=True, log_loss=True)
        with torch.no_grad():
            adv_pred.append(model(adv).float().argmax(1).cpu())
        losses.append(L)
    Lm = torch.cat(losses, dim=1).double().numpy()          # [steps+1, N]
    lab = np.asarray(labels, dtype=np.int64)
    ap_, cp_ = torch.cat(adv_pred).numpy(), torch.cat(clean_pred).numpy()
    diffs = Lm[1:] - Lm[:-1]
    tol = MONO_REL_TOL * np.maximum(np.abs(Lm[:-1]), np.finfo(np.float64).tiny)
    decreasing = diffs < -tol                                 # [steps, N]
    n_dec = decreasing.sum(0)
    _write_npz(rd, LOSSES_FILE, indices=np.asarray(idx, dtype=np.int64), labels=lab, loss=Lm,
               n_decreasing=n_dec, clean_pred=cp_, adv_pred=ap_)
    finite = np.isfinite(Lm).all(0)
    summary = {
        "frac_non_decreasing": float(np.mean(n_dec == 0)),
        "mean_decreasing_steps": float(n_dec.mean()),
        "total_decreasing_steps": int(n_dec.sum()),
        "max_decreasing_steps": int(n_dec.max()) if n_dec.size else None,
        "frac_final_gt_start": float(np.mean(Lm[-1] > Lm[0])),
        "mean_loss_start": float(np.nanmean(Lm[0])), "mean_loss_final": float(np.nanmean(Lm[-1])),
        "mean_curve": np.nanmean(Lm, axis=1).tolist(), "median_curve": np.nanmedian(Lm, axis=1).tolist(),
        "frac_images_nonfinite_loss": float(np.mean(~finite)),
        "clean_acc": float(np.mean(cp_ == lab)), "robust_acc_final": float(np.mean(ap_ == lab)),
        "monotonic_rel_tol": MONO_REL_TOL,
    }
    print(f"[grad_sanity] pgdloss frac_non_decreasing={summary['frac_non_decreasing']:.3f} "
          f"mean_dec_steps={summary['mean_decreasing_steps']:.2f} "
          f"robust_final={summary['robust_acc_final']:.3f}", flush=True)
    return {"summary": summary, "subset": sub, "checkpoint": info["checkpoint"],
            "model_counts": info["counts"], "defense": args.defense, "precision": args.precision,
            "on_twin": bool(args.on_twin),
            "attack_params": {"name": "pgd", "eps": eps, "alpha": alpha, "steps": steps,
                              "random_start": True, "lib": "attacks.pgd_logged.pgd_logged",
                              "per_batch_seed": "utils.seeding.per_batch_seed(attack_seed, b)"}}


# ── logits (E4d) ──────────────────────────────────────────────────────────────

def _autocast_on() -> bool:
    """torch.is_autocast_enabled for CUDA across torch versions."""
    import torch

    try:
        return bool(torch.is_autocast_enabled("cuda"))
    except TypeError:
        return bool(torch.is_autocast_enabled())


def _first_tensor(obj: Any):
    """First tensor in a (nested) tuple/list/dict, or None."""
    import torch

    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, (tuple, list)):
        for o in obj:
            t = _first_tensor(o)
            if t is not None:
                return t
    if isinstance(obj, dict):
        for o in obj.values():
            t = _first_tensor(o)
            if t is not None:
                return t
    return None


class DtypeTrace:
    """Forward hooks on every module; records one entry per module (first call)."""

    def __init__(self, model) -> None:
        self.records: list[dict] = []
        self._seen: set = set()
        self._handles = []
        for name, mod in model.named_modules():
            if name == "":
                continue
            self._handles.append(mod.register_forward_hook(self._make(name)))

    def _make(self, name: str):
        def hook(mod, inp, out):  # noqa: ANN001
            if name in self._seen:
                return
            self._seen.add(name)
            ti, to = _first_tensor(inp), _first_tensor(out)
            self.records.append({"module": name, "type": type(mod).__name__,
                                 "in_dtype": str(ti.dtype) if ti is not None else None,
                                 "out_dtype": str(to.dtype) if to is not None else None,
                                 "autocast": _autocast_on()})
        return hook

    def remove(self) -> None:
        """Detach all hooks."""
        for h in self._handles:
            h.remove()
        self._handles = []


def _stage(name: str) -> str:
    """Collapse wrapper prefixes and block indices: 'm.blocks.3.attn.qkv' → 'blocks.*.attn.qkv'."""
    n = re.sub(r"^(m\.|model\.|module\.)+", "", name)
    return re.sub(r"blocks\.\d+", "blocks.*", n)


def summarise_trace(records: list[dict]) -> list[dict]:
    """Per stage: module types, input/output dtypes, autocast flags, count (call order kept)."""
    out: dict[str, dict] = {}
    for r in records:
        s = _stage(r["module"])
        e = out.setdefault(s, {"stage": s, "types": set(), "in_dtypes": set(), "out_dtypes": set(),
                               "autocast": set(), "count": 0})
        e["types"].add(r["type"])
        e["in_dtypes"].add(str(r["in_dtype"]))
        e["out_dtypes"].add(str(r["out_dtype"]))
        e["autocast"].add(bool(r["autocast"]))
        e["count"] += 1
    return [{**e, "types": sorted(e["types"]), "in_dtypes": sorted(e["in_dtypes"]),
             "out_dtypes": sorted(e["out_dtypes"]), "autocast": sorted(e["autocast"])}
            for e in out.values()]


def run_logits(args, cfg, rev, ev, ds, n, data_seed, attack_seed, bs, nw, rd) -> dict:
    """E4d measurement; returns the metrics block."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from utils.metrics_v2 import imagenette_imagenet_indices, restrict_argmax

    q = args.precision
    if q == "fp32":
        raise SystemExit("logits compares FP32 with a quantized model: use --precision int8|int4")
    fp, info_a = ev.load_one(ev._target("fp32", "none", None, "auto", "fp32"), cfg,
                             {"dataset": ds, "model": args.model})
    qm, info_b = ev.load_one(ev._target(q, "none", None, "auto", q), cfg, {"dataset": ds, "model": args.model})
    dset, idx, labels, sub = _data(ev, cfg, ds, n, data_seed)
    r10 = ds == "imagenette" and bool((rev.get("eval") or {}).get("restrict10_also", False))
    idx10 = imagenette_imagenet_indices() if r10 else None
    za_all, zb_all = [], []
    traces = {}
    for b, (x, y) in enumerate(_loader(dset, idx, bs, nw)):
        x = x.cuda(non_blocking=True)
        tr = (DtypeTrace(fp), DtypeTrace(qm)) if b == 0 else None
        with torch.no_grad():
            za = fp(x).float()
            zb = qm(x).float()
        if tr is not None:
            for t in tr:
                t.remove()
            traces = {"fp32": tr[0].records, q: tr[1].records}
        za_all.append(za.cpu())
        zb_all.append(zb.cpu())
    za, zb = torch.cat(za_all), torch.cat(zb_all)
    lab = np.asarray(labels, dtype=np.int64)
    d = (za - zb).abs()
    lpa, lpb = F.log_softmax(za, dim=1), F.log_softmax(zb, dim=1)
    kl = (lpa.exp() * (lpa - lpb)).sum(1).numpy()               # KL(p_FP32 || p_Q) per image
    pa, pb = za.argmax(1).numpy(), zb.argmax(1).numpy()
    out = {
        "precision_a": "fp32", "precision": q, "defense": "none", "subset": sub,
        "logits": {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                   "per_image_max_abs_diff": _summ(d.amax(1).numpy()),
                   "top1_agree": float(np.mean(pa == pb)),
                   "kl_mean": float(kl.mean()), "kl": _summ(kl),
                   "kl_direction": "KL(p_fp32 || p_quantized), natural log"},
        "clean_acc_a": float(np.mean(pa == lab)), "clean_acc_b": float(np.mean(pb == lab)),
        "dtype_trace": {k: {"stages": summarise_trace(v), "modules": v} for k, v in traces.items()},
        "checkpoint": {"a": info_a["checkpoint"], "b": info_b["checkpoint"]},
        "model_counts": {"a": info_a["counts"], "b": info_b["counts"]},
    }
    if r10:
        ra, rb = restrict_argmax(za.numpy(), idx10), restrict_argmax(zb.numpy(), idx10)
        out["restrict10"] = {"clean_acc_a": float(np.mean(ra == lab)), "clean_acc_b": float(np.mean(rb == lab)),
                             "top1_agree": float(np.mean(ra == rb))}
    print(f"[grad_sanity] logits max|d|={out['logits']['max_abs_diff']:.4g} "
          f"top1_agree={out['logits']['top1_agree']:.3f} KL={out['logits']['kl_mean']:.3g} "
          f"clean fp32={out['clean_acc_a']:.3f} {q}={out['clean_acc_b']:.3f}", flush=True)
    return out


RUNNERS = {"cosine": run_cosine, "pgdloss": run_pgdloss, "logits": run_logits}


# ── main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    """Parse, run one check, write. Exit 0 done/skipped, 1 failed, 3 missing, 5 busy (run_queue re-defers 3/5; 4 means "deadline")."""
    args = build_parser().parse_args(argv)
    gpu_info = setup_gpu(args.gpu)
    import yaml

    rev = yaml.safe_load(Path(args.revision_config).read_text(encoding="utf-8"))
    ds = canonical_dataset(args.dataset)
    short = "tiny" if ds == "tiny-imagenet" else "imagenette"
    defense = getattr(args, "defense", "none")
    ckpt = _ckpt_arg(args)
    if defense == "none" and ckpt:
        raise SystemExit("--ckpt given with --defense none; give a defense tag")
    if defense != "none" and not ckpt:
        raise SystemExit(f"--defense {defense} needs --ckpt")
    if args.cmd in ("cosine", "logits") and args.precision == "fp32":
        raise SystemExit(f"{args.cmd} compares against a quantized model: use --precision int8|int4")
    n = int(rev["grad_sanity"][N_KEY[args.cmd]])
    if args.smoke:
        n = min(n, int(rev["smoke"]["n_images"]))
    data_seed = int(rev["seeds"]["data_seed"]) if args.data_seed is None else int(args.data_seed)
    attack_seed = int(rev["seeds"]["attack_seed"]) if args.attack_seed is None else int(args.attack_seed)
    bs = int(rev["eval"]["batch_size"]) if args.batch_size is None else int(args.batch_size)

    if args.cmd == "logits":
        parts = [short, "fp32_vs", args.precision]
    else:
        parts = [short, args.precision, defense] + (["twin"] if getattr(args, "on_twin", False) else [])
    if args.data_seed is not None:
        parts.append(f"ds{data_seed}")
    if args.attack_seed is not None and args.cmd == "pgdloss":
        parts.append(f"as{attack_seed}")
    if args.batch_size is not None:
        parts.append(f"bs{bs}")
    if args.smoke:
        parts.append("smoke")
    name = args.run_name or "_".join(parts)
    root = Path(args.out).expanduser().resolve() if args.out else resolve_results_root()
    rd = rio.run_dir(root, args.exp_id, name)
    if ckpt and not Path(ckpt).is_file():
        print(f"[grad_sanity] MISSING: checkpoint not found: {ckpt}\nADVC_STATUS: missing", flush=True)
        return 3
    if rio.is_done(rd) and not args.force:
        prev = rio.read_metrics(rd) or {}
        prev_sha = (prev.get("checkpoint") or {}).get("file_sha256")
        if ckpt and prev_sha and prev_sha != rio.file_sha256(ckpt)["sha256"]:
            print(f"[grad_sanity] ERROR: {rd} is done for a different checkpoint; use --force or --run-name",
                  flush=True)
            return 1
        print(f"[grad_sanity] skip (done): {rd}\nADVC_STATUS: skipped", flush=True)
        return 0
    rd.mkdir(parents=True, exist_ok=True)
    try:
        lock = rio.RunLock(rd, info={"argv": sys.argv, "exp_id": args.exp_id, "run_name": name}).acquire()
    except rio.LockBusy as exc:
        print(f"[grad_sanity] BUSY: {exc}\nADVC_STATUS: busy", flush=True)
        return 5
    try:
        import torch
        from utils.exp_config import config_for_dataset
        from utils.seeding import seed_everything, set_eval_determinism

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; this script never runs on CPU (CLAUDE.md).")
        cfg = config_for_dataset(args.base_config, ds)
        ev = load_evaluate_module()
        det = set_eval_determinism(False)
        seed_everything(attack_seed)
        nw = int(cfg["eval"]["num_workers"])
        t0 = time.time()
        block = RUNNERS[args.cmd](args, cfg, rev, ev, ds, n, data_seed, attack_seed, bs, nw, rd)
        rec = {"schema": f"advc_grad_sanity_{args.cmd}_v1", "exp_id": args.exp_id, "run_name": name,
               "status": "done", "subcommand": args.cmd, "dataset": ds, "args": vars(args),
               "smoke": bool(args.smoke), "n_images": int(n), "data_seed": data_seed,
               "attack_seed": attack_seed, "batch_size": bs, **block,
               "config": {"base": {k: cfg.get(k) for k in ("seed", "dataset", "models", "compression",
                                                            "pgd", "eval")},
                          "revision": {"grad_sanity": rev.get("grad_sanity"), "seeds": rev.get("seeds"),
                                       "eval": rev.get("eval"), "smoke": rev.get("smoke")}},
               "env_info": {**rio.env_info(), "gpu_setup": gpu_info, "determinism": det},
               "wall_seconds": round(time.time() - t0, 3)}
        rio.write_metrics(rd, rec)
        print(f"[grad_sanity] wrote {rd}\nADVC_STATUS: done", flush=True)
        return 0
    except BaseException as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        print(tb, flush=True)
        rio.write_failed(rd, exc, tb, extra={"argv": sys.argv, "run_name": name})
        if isinstance(exc, KeyboardInterrupt):
            raise
        print("ADVC_STATUS: failed", flush=True)
        return 1
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
