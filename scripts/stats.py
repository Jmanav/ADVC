"""
scripts/stats.py — E8: bootstrap CIs, paired differences, exact McNemar, Holm.

CPU only. Reads every finished eval run through utils/results_index.py
(metrics.json + preds.npz), never re-evaluates a model, and writes

    <root>/E8_stats/stats.json
    <root>/E8_stats/stats_runs.csv          one row per (run, prediction rule)
    <root>/E8_stats/stats_comparisons.csv   one row per paired comparison
    <root>/E8_stats/stats_refused.csv       pairs refused, with the reason

What is computed
----------------
Per run and prediction rule ("full" = argmax over all logits, the paper
default; "r10" = Imagenette argmax restricted to the 10 Imagenette logits, when
preds.npz has clean_pred10 / adv_pred10): clean_acc, robust_acc, asr_all,
asr_on_correct, gap, each with a percentile bootstrap CI (revision.yaml
stats.bootstrap_resamples resamples of the image indices, level stats.ci,
RNG numpy default_rng(stats.seed) re-seeded for every quantity so a number
does not depend on the order runs are processed).

Paired comparisons (difference = b − a in robust accuracy, also clean acc):
  * defense comparisons inside one exp_id and one cell
    (dataset, precision, attack configuration, rule):
        none → at, none → at_kd, at → at_kd
    Defended runs are paired only when their train identity (recipe,
    train_seed, teacher, train_attack) agrees; a missing value on one side is
    a wildcard and is recorded in the comparison's "notes".
  * variant comparisons (VARIANT_COMPARISONS below), e.g. FGSM-AT vs PGD-AT.
  For each pair: the SAME bootstrap index resample is applied to both runs,
  which requires identical preds.npz `indices` arrays (and labels); otherwise
  the pair is refused with the reason. Exact McNemar test on the discordant
  pairs (b = a right & b wrong, c = a wrong & b right):
  scipy.stats.binomtest(b, b + c, 0.5, two-sided); p = 1 when b + c = 0.

Multiple testing: Holm step-down within each family. A family is
(FAMILIES key, dataset, rule) — i.e. one paper table on one dataset under one
prediction rule. Comparisons from an exp_id that no family lists are
corrected within the family "unassigned:<exp_id>" (still per dataset × rule).

Smoke runs (args.smoke true) are ignored unless --include-smoke.

Usage
-----
    python scripts/stats.py                      # root from RESULTS_DIR / Kaggle default
    python scripts/stats.py --root /kaggle/working/results
    python scripts/stats.py --include-smoke --out /tmp/stats_smoke
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils import results_index as ri  # noqa: E402
from utils.results_index import EXP  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **_kw):  # type: ignore[no-redef]
        return it

# ── Families (one per paper table; Holm is applied within family × dataset × rule) ──
# "exp_ids": the eval exp_ids whose defense comparisons belong to the family.
# "variants": names in VARIANT_COMPARISONS that belong to the family.
FAMILIES: dict[str, dict] = {
    "main":            {"table": "t02_main",            "exp_ids": [EXP["E2"]], "variants": []},
    "transfer":        {"table": "t04c_transfer",       "exp_ids": [EXP["E4c"]], "variants": []},
    "eps_sweep":       {"table": "t05_eps_sweep",       "exp_ids": [EXP["E5"]], "variants": []},
    "patch_fixed":     {"table": "t06_patch_fixed",     "exp_ids": [EXP["E6"]],
                        "variants": ["patch_fixed_vs_random"]},
    "combined":        {"table": "t07_combined",        "exp_ids": [EXP["E7"]], "variants": []},
    "robust_teacher":  {"table": "t09_robust_teacher",  "exp_ids": [EXP["T2_eval"]],
                        "variants": ["robust_vs_clean_teacher"]},
    "pgd_at":          {"table": "t10_pgd_at",          "exp_ids": [EXP["T3_eval"]],
                        "variants": ["pgd_at_vs_fgsm_at"]},
}

# Variant comparisons: a = baseline runs, b = variant runs (canonical-column
# filters); `match` = canonical columns that must agree (attack config is
# matched separately unless "attack_cfg" is omitted from `match`).
VARIANT_COMPARISONS: dict[str, dict] = {
    "robust_vs_clean_teacher": {
        "a": {"exp_id": EXP["E2"], "defense": "at_kd"},
        "b": {"exp_id": EXP["T2_eval"], "defense": "at_kd"},
        "match": ["dataset", "precision", "defense", "train_seed", "attack_cfg"],
    },
    "pgd_at_vs_fgsm_at": {
        "a": {"exp_id": EXP["E2"], "defense": ["at", "at_kd"]},
        "b": {"exp_id": EXP["T3_eval"], "defense": ["at", "at_kd"]},
        "match": ["dataset", "precision", "defense", "train_seed", "train_eps", "attack_cfg"],
    },
    # Fixed-location patch (E6) vs the paper's random-location patch (E2 patch).
    # The attack configs differ by design (patch_loc), so only `attack` is matched.
    "patch_fixed_vs_random": {
        "a": {"exp_id": EXP["E2"], "attack": "patch"},
        "b": {"exp_id": EXP["E6"], "attack": "patch"},
        "match": ["dataset", "precision", "defense", "recipe", "train_seed", "attack"],
    },
}

DEFENSE_PAIRS: list[tuple[str, str]] = [("none", "at"), ("none", "at_kd"), ("at", "at_kd")]

OUT_DIR_NAME = EXP["E8"]


# ── Config ────────────────────────────────────────────────────────────────────

def load_stats_cfg() -> dict:
    """revision.yaml `stats` block (bootstrap_resamples, ci, seed)."""
    with open(_ROOT / "configs" / "revision.yaml", "r", encoding="utf-8") as f:
        rev = yaml.safe_load(f)
    s = rev["stats"]
    return {"resamples": int(s["bootstrap_resamples"]), "ci": float(s["ci"]), "seed": int(s["seed"])}


# ── Per-image arrays ──────────────────────────────────────────────────────────

def run_arrays(row: pd.Series, rule: str) -> dict | None:
    """Per-image arrays of one run under prediction `rule`, or None if absent.

    Returns:
        {"indices", "labels", "clean_ok", "adv_ok" (None for clean-only runs)}
    """
    z = ri.run_preds(row)
    if z is None:
        return None
    ck, ak = ri.PRED_RULES[rule]
    if ck not in z or "labels" not in z:
        return None
    labels = z["labels"].astype(np.int64).reshape(-1)
    clean_ok = z[ck].astype(np.int64).reshape(-1) == labels
    adv_ok = (z[ak].astype(np.int64).reshape(-1) == labels) if ak in z else None
    idx = z["indices"].astype(np.int64).reshape(-1) if "indices" in z else None
    return {"indices": idx, "labels": labels, "clean_ok": clean_ok, "adv_ok": adv_ok}


# ── Bootstrap ─────────────────────────────────────────────────────────────────

def _resample_sums(cols: list[np.ndarray], n: int, cfg: dict, chunk: int = 500) -> list[np.ndarray]:
    """Bootstrap sums of each 0/1 column over the same index resamples.

    Args:
        cols: List of (n,) arrays (bool or int).
        n: Number of images.
        cfg: {"resamples", "seed"}.
        chunk: Resamples per chunk (memory bound: chunk * n int64).

    Returns:
        List of (resamples,) int64 arrays, one per column.
    """
    rng = np.random.default_rng(cfg["seed"])
    B = cfg["resamples"]
    out = [np.empty(B, dtype=np.int64) for _ in cols]
    mats = [np.asarray(c).astype(np.int64) for c in cols]
    done = 0
    while done < B:
        m = min(chunk, B - done)
        idx = rng.integers(0, n, size=(m, n))
        for o, c in zip(out, mats):
            o[done:done + m] = c[idx].sum(axis=1)
        done += m
    return out


def _ci(samples: np.ndarray, level: float) -> list[float | None]:
    """Percentile interval of finite bootstrap samples."""
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return [None, None]
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(s, [a, 1.0 - a])
    return [float(lo), float(hi)]


def run_stats(arr: dict, cfg: dict) -> dict:
    """Point estimates + bootstrap CIs for one run."""
    n = int(arr["clean_ok"].size)
    co = arr["clean_ok"]
    out: dict[str, Any] = {"n": n}
    if n == 0:
        return out
    if arr["adv_ok"] is None:
        (s_c,) = _resample_sums([co], n, cfg)
        out["clean_acc"] = {"value": float(co.mean()), "ci": _ci(s_c / n, cfg["ci"])}
        return out
    ao = arr["adv_ok"]
    flip = co & ~ao
    s_c, s_a, s_f = _resample_sums([co, ao, flip], n, cfg)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot_asr_c = np.where(s_c > 0, s_f / np.maximum(s_c, 1), np.nan)
    nc = int(co.sum())
    out.update({
        "clean_acc": {"value": float(co.mean()), "ci": _ci(s_c / n, cfg["ci"])},
        "robust_acc": {"value": float(ao.mean()), "ci": _ci(s_a / n, cfg["ci"])},
        "asr_all": {"value": float(1.0 - ao.mean()), "ci": _ci(1.0 - s_a / n, cfg["ci"])},
        "asr_on_correct": {"value": (float(flip.sum() / nc) if nc else None),
                           "ci": _ci(boot_asr_c, cfg["ci"])},
        "gap": {"value": float(co.mean() - ao.mean()), "ci": _ci((s_c - s_a) / n, cfg["ci"])},
        "n_initially_correct": nc,
    })
    return out


def mcnemar_exact(a_ok: np.ndarray, b_ok: np.ndarray) -> dict:
    """Exact two-sided McNemar test on paired 0/1 outcomes."""
    from scipy.stats import binomtest

    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
    return {"b_a_right_b_wrong": b, "c_a_wrong_b_right": c, "p": p}


def paired_stats(a: dict, b: dict, cfg: dict) -> dict:
    """Bootstrap CI of (b − a) in robust and clean accuracy on the same indices + McNemar."""
    n = int(a["clean_ok"].size)
    out: dict[str, Any] = {"n": n}
    cols = [a["clean_ok"], b["clean_ok"]]
    have_adv = a["adv_ok"] is not None and b["adv_ok"] is not None
    if have_adv:
        cols += [a["adv_ok"], b["adv_ok"]]
    sums = _resample_sums(cols, n, cfg)
    d_clean = (sums[1] - sums[0]) / n
    out["clean_diff"] = {"value": float(b["clean_ok"].mean() - a["clean_ok"].mean()),
                         "ci": _ci(d_clean, cfg["ci"])}
    out["mcnemar_clean"] = mcnemar_exact(a["clean_ok"], b["clean_ok"])
    if have_adv:
        d_rob = (sums[3] - sums[2]) / n
        out["robust_a"] = float(a["adv_ok"].mean())
        out["robust_b"] = float(b["adv_ok"].mean())
        out["robust_diff"] = {"value": out["robust_b"] - out["robust_a"], "ci": _ci(d_rob, cfg["ci"])}
        out["mcnemar"] = mcnemar_exact(a["adv_ok"], b["adv_ok"])
    return out


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


# ── Pairing ───────────────────────────────────────────────────────────────────

def _same_subset(a: dict, b: dict, ra: pd.Series, rb: pd.Series) -> str | None:
    """None if both runs scored the identical image list, else the refusal reason."""
    if a["indices"] is None or b["indices"] is None:
        return "preds.npz lacks `indices`"
    if a["indices"].shape != b["indices"].shape or not np.array_equal(a["indices"], b["indices"]):
        return (f"indices differ (n={a['indices'].size} vs {b['indices'].size}, "
                f"subset_sha {ra.get('subset_sha')} vs {rb.get('subset_sha')})")
    if not np.array_equal(a["labels"], b["labels"]):
        return "same indices but labels differ"
    sa, sb = ra.get("subset_sha"), rb.get("subset_sha")
    if not ri.is_missing(sa) and not ri.is_missing(sb) and sa != sb:
        return f"subset_sha differs ({sa} vs {sb}) although indices match"
    return None


def _train_compatible(ra: pd.Series, rb: pd.Series) -> tuple[bool, list[str]]:
    """Defended runs must share train identity; missing values are wildcards (noted)."""
    notes: list[str] = []
    if ra.get("defense") == "none" or rb.get("defense") == "none":
        return True, notes
    both_kd = ra.get("defense") == "at_kd" and rb.get("defense") == "at_kd"
    for c in ri.TRAIN_ID_COLS:
        if c in ri.TEACHER_COLS and not both_kd:  # AT has no teacher
            continue
        va, vb = ra.get(c), rb.get(c)
        if ri.is_missing(va) or ri.is_missing(vb):
            if not (ri.is_missing(va) and ri.is_missing(vb)):
                notes.append(f"{c} unknown on one side ({va!r} vs {vb!r})")
            continue
        if va != vb:
            return False, notes
    return True, notes


def _match_value(row: pd.Series, col: str) -> Any:
    """Value used for matching a variant pair."""
    if col == "attack_cfg":
        return ri.attack_cfg_key(row)
    v = row.get(col)
    return None if ri.is_missing(v) else ri._hashable(v)


def _family_of_exp(exp_id: str) -> str:
    """Family name that owns defense comparisons of `exp_id`."""
    for name, f in FAMILIES.items():
        if exp_id in f["exp_ids"]:
            return name
    return f"unassigned:{exp_id}"


def _family_of_variant(vname: str) -> str:
    """Family name that owns variant comparison `vname`."""
    for name, f in FAMILIES.items():
        if vname in f["variants"]:
            return name
    return f"unassigned:{vname}"


def _rule_list(row: pd.Series) -> list[str]:
    """Prediction rules available for a row (full always; r10 if its arrays exist)."""
    z = ri.run_preds(row)
    if z is None:
        return []
    return [r for r, (ck, _) in ri.PRED_RULES.items() if ck in z]


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="E8 statistics (CPU only).")
    ap.add_argument("--root", default=None, help="results root (default: RESULTS_DIR / Kaggle default)")
    ap.add_argument("--out", default=None, help="output dir (default: <root>/E8_stats)")
    ap.add_argument("--include-smoke", action="store_true", help="also use runs with args.smoke true")
    ap.add_argument("--resamples", type=int, default=None, help="override stats.bootstrap_resamples (testing only)")
    args = ap.parse_args()

    root = ri.default_root(args.root)
    cfg = load_stats_cfg()
    if args.resamples:
        cfg["resamples"] = int(args.resamples)
    out_dir = Path(args.out) if args.out else root / OUT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = ri.build_index(root)
    ev = ri.eval_runs(df_all, include_smoke=args.include_smoke)
    print(f"[stats] root={root}  eval runs={len(ev)} (smoke {'in' if args.include_smoke else 'ex'}cluded)")

    # Per-run statistics
    runs_out: list[dict] = []
    skipped: list[dict] = []
    arrays: dict[tuple[str, str], dict] = {}
    for _, row in tqdm(list(ev.iterrows()), desc="runs"):
        rules = _rule_list(row)
        if not rules:
            skipped.append({"run": row["run_rel"], "reason": "no preds.npz or no clean_pred"})
            continue
        for rule in rules:
            arr = run_arrays(row, rule)
            if arr is None:
                continue
            arrays[(row["run_rel"], rule)] = arr
            st = run_stats(arr, cfg)
            # Consistency with metrics.json (full rule only)
            check: dict[str, Any] = {}
            if rule == "full":
                for k in ("clean_acc", "robust_acc"):
                    mv = row.get(k)
                    if k in st and not ri.is_missing(mv):
                        check[f"{k}_matches_metrics"] = bool(abs(float(mv) - st[k]["value"]) < 1e-9)
            entry = {
                "run": row["run_rel"], "rule": rule, "exp_id": row.get("exp_id"),
                "dataset": row.get("dataset"), "precision": row.get("precision"),
                "defense": row.get("defense"), "attack": row.get("attack"),
                "attack_cfg": dict(ri.attack_cfg_key(row)), "train_id": dict(ri.train_id_key(row)),
                "subset_sha": row.get("subset_sha"), **st, "check": check,
            }
            if any(v is False for v in check.values()):
                print(f"[stats] WARNING: {row['run_rel']} preds.npz disagrees with metrics.json: {check}")
            runs_out.append(entry)

    # Pair candidates
    comps: list[dict] = []
    refused: list[dict] = []

    def try_pair(ra: pd.Series, rb: pd.Series, rule: str, kind: str, label: str,
                 family: str, notes: list[str]) -> None:
        a = arrays.get((ra["run_rel"], rule))
        b = arrays.get((rb["run_rel"], rule))
        base = {"kind": kind, "comparison": label, "family": family, "rule": rule,
                "dataset": ra.get("dataset"), "precision": ra.get("precision"),
                "attack": ra.get("attack"), "a": ra["run_rel"], "b": rb["run_rel"],
                "a_defense": ra.get("defense"), "b_defense": rb.get("defense")}
        if a is None or b is None:
            refused.append({**base, "reason": f"no {rule} arrays on one side"})
            return
        why = _same_subset(a, b, ra, rb)
        if not why and a["clean_ok"].size == 0:
            why = "zero images"
        if why:
            refused.append({**base, "reason": why})
            return
        comps.append({**base, "attack_cfg_a": dict(ri.attack_cfg_key(ra)),
                      "attack_cfg_b": dict(ri.attack_cfg_key(rb)),
                      "notes": notes, **paired_stats(a, b, cfg)})

    # Defense comparisons inside exp_id × cell
    ev_ok = ev[ev["run_rel"].map(lambda r: any((r, x) in arrays for x in ri.PRED_RULES))]
    groups: dict[tuple, list[pd.Series]] = {}
    for _, row in ev_ok.iterrows():
        key = (row.get("exp_id"), row.get("dataset"), row.get("precision"), ri.attack_cfg_key(row))
        groups.setdefault(key, []).append(row)
    for key, rows in tqdm(list(groups.items()), desc="defense pairs"):
        by_def: dict[str, list[pd.Series]] = {}
        for r in rows:
            by_def.setdefault(str(r.get("defense")), []).append(r)
        fam = _family_of_exp(str(key[0]))
        for d1, d2 in DEFENSE_PAIRS:
            for ra in by_def.get(d1, []):
                for rb in by_def.get(d2, []):
                    ok, notes = _train_compatible(ra, rb)
                    if not ok:
                        continue
                    for rule in ri.PRED_RULES:
                        if (ra["run_rel"], rule) in arrays and (rb["run_rel"], rule) in arrays:
                            try_pair(ra, rb, rule, "defense", f"{d1}->{d2}", fam, notes)

    # Variant comparisons
    for vname, spec in VARIANT_COMPARISONS.items():
        fam = _family_of_variant(vname)
        A = ri.find(ev_ok, where=spec["a"])
        Bdf = ri.find(ev_ok, where=spec["b"])
        for _, ra in A.iterrows():
            for _, rb in Bdf.iterrows():
                notes: list[str] = []
                ok = True
                for col in spec["match"]:
                    va, vb = _match_value(ra, col), _match_value(rb, col)
                    if va is None or vb is None:
                        if va != vb:
                            notes.append(f"{col} unknown on one side ({va!r} vs {vb!r})")
                        continue
                    if va != vb:
                        ok = False
                        break
                if not ok:
                    continue
                for rule in ri.PRED_RULES:
                    if (ra["run_rel"], rule) in arrays and (rb["run_rel"], rule) in arrays:
                        try_pair(ra, rb, rule, "variant", vname, fam, notes)

    # Holm within family × dataset × rule (robust-acc McNemar p-values;
    # clean-only comparisons use the clean McNemar p)
    fam_groups: dict[tuple, list[int]] = {}
    for i, c in enumerate(comps):
        fam_groups.setdefault((c["family"], c["dataset"], c["rule"]), []).append(i)
    for key, ids in fam_groups.items():
        ps = [(comps[i].get("mcnemar") or comps[i]["mcnemar_clean"])["p"] for i in ids]
        for i, padj in zip(ids, holm(ps)):
            comps[i]["p_holm"] = padj
            comps[i]["holm_family"] = "|".join(str(k) for k in key)
            comps[i]["holm_m"] = len(ids)

    stats = {
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "root": str(root), "include_smoke": bool(args.include_smoke),
        "bootstrap": {**cfg, "method": "percentile, image indices resampled with replacement"},
        "families": FAMILIES, "variant_comparisons": VARIANT_COMPARISONS,
        "defense_pairs": DEFENSE_PAIRS,
        "runs": runs_out, "comparisons": comps, "refused": refused, "skipped": skipped,
    }
    with open(out_dir / "stats.json.tmp", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1, default=str)
    os.replace(out_dir / "stats.json.tmp", out_dir / "stats.json")

    def _flat_rows(items: list[dict]) -> list[dict]:
        return [ri.flatten({k: v for k, v in it.items() if k not in ("attack_cfg_a", "attack_cfg_b")},
                           skip=()) for it in items]

    for name, items in (("stats_runs.csv", runs_out), ("stats_comparisons.csv", comps),
                        ("stats_refused.csv", refused)):
        rows = _flat_rows(items)
        cols = sorted({k for r in rows for k in r})
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (list, tuple, dict)) else v)
                            for k, v in r.items()})
    print(f"[stats] runs={len(runs_out)} comparisons={len(comps)} refused={len(refused)} "
          f"skipped={len(skipped)} → {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
