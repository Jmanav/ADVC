#!/usr/bin/env python
"""
scripts/efficiency.py — E3: edge-efficiency measurements of one model on the GPU.

    python scripts/efficiency.py --dataset tiny --precision int8
    python scripts/efficiency.py --dataset imagenette --precision int4 --defense at \
        --ckpt $RESULTS_DIR/R0_train/<run>/ckpt_last.pt
    python scripts/efficiency.py --dataset tiny --precision fp32 --smoke

Writes <root>/<exp_id>/<run_name>/metrics.json (exp_id default E3_efficiency,
run_name = <ds>_<precision>_<defense>[_tf32][_smoke], deterministic).

Measured (all with model.eval() and torch.no_grad(); input = torch.rand in
[0,1] pixel space, normalised with base.yaml dataset.mean/std, shape
(B, 3, image_size, image_size), seeded with revision.yaml seeds.data_seed):

  params            models/loader.py:count_params: logical parameter counts and
                    bytes of parameters + buffers + bitsandbytes quant state
                    (INT8 SCB; NF4 absmax / quant_map / nested state).
  trainable_elements_in_training
                    defended slim checkpoints: elements the defense trained
                    (the loaded model itself has requires_grad=False).
  census            number of nn.Linear modules by exact class
                    (Linear8bitLt / Linear4bit / Linear). Defended models are
                    mixed precision: last N blocks + head dequantised to fp32.
  state_dict        torch.save(model.state_dict()) to a temp file, size measured,
                    file deleted. NOTE: bitsandbytes state_dicts are not just
                    weights: INT8 entries carry `SCB` (+ `weight_format`), NF4
                    entries carry `absmax`, `quant_map`, nested-quant tensors and a
                    packed `quant_state.bitsandbytes__nf4` blob; the INT8 head
                    includes the cuBLASLt padding rows (multiple of 16). Those
                    keys are counted separately under state_dict.quant_*.
  ckpt_file_bytes   size of the defended checkpoint file itself (slim = only the
                    trained tensors; the base is rebuilt by load_model).
  memory.bs<B>      torch.cuda.max_memory_allocated after reset_peak_memory_stats
                    for one forward at batch B (revision.yaml efficiency.memory_batches);
                    includes the resident weights. Also weights_resident (allocated
                    after load, before any input) and peak − weights_resident.
  latency           batch efficiency.latency_batch: warmup_iters untimed forwards,
                    then timed_iters forwards, each bracketed by
                    torch.cuda.synchronize(); median / p90 / mean ms.
  throughput        same timing at efficiency.throughput_batch; images/s =
                    batch / median seconds (and batch * iters / total seconds).

--smoke only shortens the timing loops (SMOKE_ITERS warmup and timed iters);
batch sizes stay those of revision.yaml. INT8 at batch 64 relies on the
loader's default head padding (models/loader.py, R-002).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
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
from utils.results_index import EXP  # noqa: E402

BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"
REVISION_CONFIG = REPO_ROOT / "configs" / "revision.yaml"
SMOKE_ITERS = 2  # warmup and timed iterations in --smoke (code-path check only, never reported)
QUANT_KEY_MARKERS = ("SCB", "weight_format", "absmax", "quant_map", "quant_state", "nested")


def setup_gpu(gpu: int | None) -> dict:
    """Set CUDA_VISIBLE_DEVICES before torch is imported (same rule as scripts/evaluate.py)."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    note = None
    if gpu is not None:
        if env is None or env.strip() == "":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        elif env.strip() != str(gpu):
            note = f"CUDA_VISIBLE_DEVICES={env!r} already set; --gpu {gpu} ignored"
            print(f"[efficiency] WARNING: {note}", flush=True)
    return {"gpu_arg": gpu, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "note": note}


def load_evaluate_module():
    """Import scripts/evaluate.py as a module (its loaders are the single model-loading path)."""
    spec = importlib.util.spec_from_file_location("advc_evaluate", REPO_ROOT / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def build_parser() -> argparse.ArgumentParser:
    """CLI."""
    ap = argparse.ArgumentParser(description="E3 edge efficiency (GPU).")
    ap.add_argument("--dataset", required=True, choices=["imagenette", "tiny", "tiny-imagenet"])
    ap.add_argument("--precision", required=True, choices=["fp32", "int8", "int4"])
    ap.add_argument("--defense", default="none", help="none | at | atkd | <tag> (enters the run name)")
    ap.add_argument("--ckpt", default=None,
                    help="defended checkpoint file or its run dir (ckpt_last.pt); 'none' = undefended")
    ap.add_argument("--ckpt-format", default="auto", choices=["auto", "slim", "legacy"])
    ap.add_argument("--exp-id", default=EXP["E3"])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--out", default=None, help="results root (default utils.model_io.resolve_results_root())")
    ap.add_argument("--tf32", action="store_true", help="allow TF32 matmuls (default off, as evaluate.py)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", default="deit_small")
    ap.add_argument("--base-config", default=str(BASE_CONFIG))
    ap.add_argument("--revision-config", default=str(REVISION_CONFIG))
    return ap


def _ms_stats(ts: list[float], batch: int, warmup: int) -> dict:
    """Latency statistics (ms) and throughput from per-iteration seconds."""
    import numpy as np

    a = np.asarray(ts, dtype=np.float64) * 1e3
    med = float(np.median(a))
    return {"batch": batch, "warmup_iters": warmup, "timed_iters": len(ts),
            "median_ms": med, "p90_ms": float(np.percentile(a, 90)), "mean_ms": float(a.mean()),
            "min_ms": float(a.min()), "max_ms": float(a.max()),
            "images_per_s": batch / (med / 1e3) if med > 0 else None,
            "images_per_s_total": batch * len(ts) / (a.sum() / 1e3) if a.sum() > 0 else None}


def make_input(batch: int, cfg: dict, seed: int):
    """Seeded random input of the eval shape, normalised like the dataloader."""
    import torch

    s = int(cfg["dataset"]["image_size"])
    g = torch.Generator().manual_seed(int(seed))
    x = torch.rand(batch, 3, s, s, generator=g)
    mean = torch.tensor(cfg["dataset"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["dataset"]["std"]).view(1, 3, 1, 1)
    return ((x - mean) / std).cuda()


def time_forward(model, batch: int, cfg: dict, seed: int, warmup: int, iters: int) -> dict:
    """Synchronised per-iteration forward timing."""
    import torch

    x = make_input(batch, cfg, seed)
    ts: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    del x
    return _ms_stats(ts, batch, warmup)


def peak_memory(model, batch: int, cfg: dict, seed: int, weights_resident: int) -> dict:
    """Peak allocated memory of one forward at `batch` (includes resident weights)."""
    import torch

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    x = make_input(batch, cfg, seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    with torch.no_grad():
        out = model(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out, x
    mb = 2 ** 20
    return {"batch": batch, "peak_bytes": int(peak), "peak_mb": peak / mb,
            "allocated_before_forward_bytes": int(before),
            "weights_resident_bytes": int(weights_resident),
            "delta_above_weights_mb": (peak - weights_resident) / mb,
            "delta_above_before_forward_mb": (peak - before) / mb}


def state_dict_size(model) -> dict:
    """Bytes of torch.save(model.state_dict()) (temp file, deleted) + key census."""
    import torch

    sd = model.state_dict()
    n_keys = len(sd)
    q_keys = [k for k in sd if any(m in k for m in QUANT_KEY_MARKERS)]
    dtype_bytes: dict[str, int] = {}
    q_bytes = 0
    for k, v in sd.items():
        if torch.is_tensor(v):
            b = v.numel() * v.element_size()
            dtype_bytes[str(v.dtype)] = dtype_bytes.get(str(v.dtype), 0) + b
            if k in q_keys:
                q_bytes += b
    with tempfile.TemporaryDirectory(prefix="advc_sd_") as td:
        p = Path(td) / "state_dict.pt"
        torch.save(sd, str(p))
        size = p.stat().st_size
    return {"bytes": int(size), "mb": size / 2 ** 20, "n_keys": n_keys, "quant_keys": len(q_keys),
            "quant_key_examples": q_keys[:6], "quant_tensor_bytes": int(q_bytes),
            "tensor_bytes_by_dtype": dtype_bytes}


def linear_census(model) -> dict:
    """Count nn.Linear-derived modules by exact class name."""
    import torch

    out: dict[str, int] = {}
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            out[type(m).__name__] = out.get(type(m).__name__, 0) + 1
    for k in ("Linear8bitLt", "Linear4bit", "Linear"):
        out.setdefault(k, 0)
    return out


def main(argv: list[str] | None = None) -> int:
    """Parse, load, measure, write. Exit 0 done/skipped, 1 failed, 3 missing, 5 busy (run_queue re-defers 3/5; 4 means "deadline")."""
    args = build_parser().parse_args(argv)
    gpu_info = setup_gpu(args.gpu)
    import yaml

    rev = yaml.safe_load(Path(args.revision_config).read_text(encoding="utf-8"))
    ds = canonical_dataset(args.dataset)
    short = "tiny" if ds == "tiny-imagenet" else "imagenette"
    ckpt = args.ckpt if args.ckpt not in (None, "", "none") else None
    if ckpt and Path(ckpt).is_dir():
        ckpt = str(Path(ckpt) / "ckpt_last.pt")
    if args.defense == "none" and ckpt:
        raise SystemExit("--ckpt given with --defense none; give a defense tag")
    if args.defense != "none" and not ckpt:
        raise SystemExit(f"--defense {args.defense} needs --ckpt")
    root = Path(args.out).expanduser().resolve() if args.out else resolve_results_root()
    name = args.run_name or "_".join([short, args.precision, args.defense]
                                     + (["tf32"] if args.tf32 else []) + (["smoke"] if args.smoke else []))
    rd = rio.run_dir(root, args.exp_id, name)
    if ckpt and not Path(ckpt).is_file():
        print(f"[efficiency] MISSING: checkpoint not found: {ckpt}\nADVC_STATUS: missing", flush=True)
        return 3
    if rio.is_done(rd) and not args.force:
        prev = rio.read_metrics(rd) or {}
        prev_sha = (prev.get("checkpoint") or {}).get("file_sha256")
        if ckpt and prev_sha and prev_sha != rio.file_sha256(ckpt)["sha256"]:
            print(f"[efficiency] ERROR: {rd} is done for a different checkpoint; use --force or --run-name",
                  flush=True)
            return 1
        print(f"[efficiency] skip (done): {rd}\nADVC_STATUS: skipped", flush=True)
        return 0

    rd.mkdir(parents=True, exist_ok=True)
    try:
        lock = rio.RunLock(rd, info={"argv": sys.argv, "exp_id": args.exp_id, "run_name": name}).acquire()
    except rio.LockBusy as exc:
        print(f"[efficiency] BUSY: {exc}\nADVC_STATUS: busy", flush=True)
        return 5
    try:
        rec = measure(args, rev, ds, ckpt, name, gpu_info)
        rio.write_metrics(rd, rec)
        print(f"[efficiency] wrote {rd}\nADVC_STATUS: done", flush=True)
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


def measure(args: argparse.Namespace, rev: dict, ds: str, ckpt: str | None, name: str, gpu_info: dict) -> dict:
    """Load the model and run every measurement; returns the metrics.json record."""
    import torch
    from models.loader import count_params
    from utils.exp_config import config_for_dataset
    from utils.seeding import set_eval_determinism

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this script never runs on CPU (CLAUDE.md).")
    cfg = config_for_dataset(args.base_config, ds)
    ev = load_evaluate_module()
    det = set_eval_determinism(bool(args.tf32))
    eff = rev["efficiency"]
    seed = int(rev["seeds"]["data_seed"])
    warmup = SMOKE_ITERS if args.smoke else int(eff["warmup_iters"])
    iters = SMOKE_ITERS if args.smoke else int(eff["timed_iters"])

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    alloc0 = torch.cuda.memory_allocated()
    target = ev._target(args.precision, args.defense, ckpt, args.ckpt_format, "target")
    model, info = ev.load_one(target, cfg, {"dataset": ds, "model": args.model})
    model.eval()
    # One forward triggers any lazy bnb state (INT8 already ran one in the loader).
    with torch.no_grad():
        model(make_input(1, cfg, seed))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    weights_resident = torch.cuda.memory_allocated() - alloc0

    counts = count_params(model)
    ck = info["checkpoint"]
    trained = None
    load = (ck.get("load") or {}) if isinstance(ck, dict) else {}
    if isinstance(load.get("trainable"), dict):
        trained = load["trainable"].get("n_elements")
    elif isinstance(ck.get("meta"), dict):
        trained = ck["meta"].get("n_trainable_elements")

    mem = {f"bs{b}": peak_memory(model, int(b), cfg, seed, weights_resident)
           for b in eff["memory_batches"]}
    lat = time_forward(model, int(eff["latency_batch"]), cfg, seed, warmup, iters)
    thr = time_forward(model, int(eff["throughput_batch"]), cfg, seed, warmup, iters)
    sd = state_dict_size(model)

    rec: dict[str, Any] = {
        "schema": "advc_efficiency_v1", "exp_id": args.exp_id, "run_name": name, "status": "done",
        "dataset": ds, "precision": args.precision, "defense": args.defense,
        "args": vars(args), "smoke": bool(args.smoke),
        "params": counts, "trainable_elements_in_training": trained,
        "census": linear_census(model),
        "state_dict": sd, "state_dict_bytes": sd["bytes"],
        "ckpt_file_bytes": Path(ckpt).stat().st_size if ckpt else None,
        "weights_resident_bytes": int(weights_resident),
        "memory": mem, "latency": lat, "throughput": thr,
        "input": {"kind": "torch.rand in [0,1], normalised with dataset.mean/std", "seed": seed,
                  "shape_per_image": [3, int(cfg["dataset"]["image_size"]), int(cfg["dataset"]["image_size"])]},
        "checkpoint": {**ck, **({"file_sha256": rio.file_sha256(ckpt)["sha256"]} if ckpt else {})},
        "config": {"base": {k: cfg.get(k) for k in ("dataset", "models", "compression", "eval")},
                   "revision": {"efficiency": eff, "seeds": rev.get("seeds")},
                   "smoke_iters": SMOKE_ITERS if args.smoke else None},
        "env_info": {**rio.env_info(), "gpu_setup": gpu_info, "determinism": det,
                     "torch_cuda_device": torch.cuda.get_device_name(0)},
        "notes": ["state_dict bytes include bitsandbytes quant-state entries (see module docstring)",
                  "peak memory includes resident weights; delta_above_weights_mb excludes them"],
    }
    print(f"[efficiency] {name}: params={counts.get('total')} bytes={counts.get('total_bytes')} "
          f"lat_med={lat['median_ms']:.2f}ms thr={thr['images_per_s']:.1f} img/s "
          f"peak={ {k: round(v['peak_mb'], 1) for k, v in mem.items()} } MB", flush=True)
    return rec


if __name__ == "__main__":
    sys.exit(main())
