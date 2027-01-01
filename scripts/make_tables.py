"""
scripts/make_tables.py — Phase 4: paper tables from the results root ONLY.

Reads <root> through utils/results_index.py (metrics.json, preds.npz,
epochs.jsonl, grads.npz, losses.npz) and <root>/E8_stats/stats.json
(scripts/stats.py), and writes, by default to <root>/tables/ (override --out):

    tNN_<name>.tex   booktabs LaTeX table (accuracies with 3 decimals)
    tNN_<name>.md    the same table in Markdown
    fig_eps_sweep.{pdf,png}, fig_co_ablation.{pdf,png}
    provenance.json  every table cell → the run dir(s) it was read from

Integrity rules (enforced here):
  * every number is read from a file a script wrote (metrics.json values,
    per-image arrays in .npz files, stats.json); nothing is typed in or estimated;
  * a missing cell renders as "—" with a footnote that distinguishes
    "run failed (failed.json present)" from "not run / missing";
  * smoke runs (args.smoke true) are never used;
  * several runs matching one cell → the most recent is shown and a footnote
    says so; provenance.json lists all of them;
  * a cell built from ≥2 runs whose saved config blocks disagree (outside the
    keys allowed to differ for that table) is flagged with ‡.

TABLE SPEC
----------
`SPEC` (below) is the single editable map from tables to the exp_ids / filters
that feed them. Exp-id names live in utils/results_index.py:EXP:

    t01_clean            E1_clean (+ E2_main patch runs, only to verify the prefix)
    t02_main[_r10]       E2_main            (fgsm / pgd / patch; r10 = Imagenette 10-way rule)
    t02c_main_tests      E8 stats, family "main" (none→AT, none→AT+KD, AT→AT+KD)
    t03_efficiency       E3_efficiency
    t04a_grad_cosine     E4a_cosine
    t04b_pgd_loss        E4b_pgdloss
    t04c_transfer        E4c_transfer (+ E2_main white-box reference)
    t04d_logits          E4d_logits
    t05_eps_sweep        E5_sweep  (+ fig_eps_sweep)
    t06_patch_fixed      E6_patch_fixed vs E2_main patch (+ E8 variant patch_fixed_vs_random)
    t07_combined         E7_combined
    t08_co_ablation      T1_co_ablation (train runs, epochs.jsonl) (+ fig_co_ablation)
    t09_robust_teacher   E8 variant robust_vs_clean_teacher (T2_robust_teacher_eval vs E2_main)
    t10_pgd_at           E8 variant pgd_at_vs_fgsm_at (T3_pgd_at_eval vs E2_main)
    t11_seeds            E2_main (train_seed 42) + T4_seeds_eval (other seeds)
    t12_config           saved config blocks of every run used above

Defended rows of the main tables (t01, t02, t05, t06, t07, t11) use only runs
whose RECORDED recipe (slim checkpoint meta) is MAIN_RECIPE, whose checkpoint
format is not legacy_* and whose exp_id is not E2_legacy; t01/t02/t05–t07 also
accept an unrecorded train_seed, t11 requires it. MAIN_TRAIN_SEED is read from
configs/revision.yaml seeds.train_seed.

Modes
-----
    python scripts/make_tables.py [--root R] [--out DIR]
    python scripts/make_tables.py --check-e0 [--root R] [--tol 0.005]
        Compares E0_repro runs with the committed legacy CSVs
        (results/<dataset>/phase1_results.csv in the repo); reference values are
        READ from those CSV rows at runtime. Prints PASS/FAIL per check and exits
        non-zero on any FAIL or missing run.
    python scripts/make_tables.py --check-legacy [--root R] [--tol 0.005]
        Every row of the committed results/<dataset>/phase*_results.csv vs the
        revision runs that re-measure it (see check_legacy). E2_legacy feeds this
        check only, never a table. Exits non-zero on any FAIL or MISSING.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils import results_index as ri  # noqa: E402
from utils.results_index import EXP  # noqa: E402

# ── Display order and labels (presentation only) ──────────────────────────────
DATASETS = ["imagenette", "tiny-imagenet"]
PRECISIONS = ["fp32", "int8", "int4"]
DEFENSES = ["none", "at", "at_kd"]
MAIN_ATTACKS = ["fgsm", "pgd", "patch"]
LABELS = {"fp32": "FP32", "int8": "INT8", "int4": "INT4", "none": "None", "at": "AT",
          "at_kd": "AT+KD", "fgsm": "FGSM", "pgd": "PGD", "patch": "Patch",
          "combined": "Combined", "transfer": "Transfer", "imagenette": "Imagenette",
          "tiny-imagenet": "TinyImageNet", "clean": "Clean"}
COLORS = {"fp32": "#2c7bb6", "int8": "#fdae61", "int4": "#d7191c"}   # utils/paper_figures.py
LINESTYLES = {"none": ":", "at": "-", "at_kd": "--"}

MAIN_RECIPE = "paper"            # configs/revision.yaml recipes.paper (Section 1 default)
T4_EXPECTED_SEEDS = [42, 43, 44]  # T4 design: seed 42 from E2_main, 43/44 from T4_seeds_eval
TRANSFER_WHITEBOX_DEFAULT = "pgd"  # white-box reference when a transfer run records no source_attack
E0_TOL_DEFAULT = 0.005           # ground rule 1 (±0.005)

# E0 checks: legacy CSV row (matched on these columns) → E0_repro run filters → metrics compared.
E0_CHECKS = [
    {"dataset": "imagenette", "csv": "results/imagenette/phase1_results.csv",
     "csv_row": {"compression": "int8", "attack": "fgsm"},
     "run": {"precision": "int8"}, "attacks": ["fgsm", "clean", "none"],
     "metrics": ["clean_acc"]},
    {"dataset": "tiny-imagenet", "csv": "results/tiny-imagenet/phase1_results.csv",
     "csv_row": {"compression": "fp32", "attack": "fgsm"},
     "run": {"precision": "fp32"}, "attacks": ["fgsm"],
     "metrics": ["clean_acc", "robust_acc"]},
]

SPEC: dict[str, dict] = {
    "t01_clean": {"exp_ids": [EXP["E1"]], "prefix_ref": {"exp_id": EXP["E2"], "attack": "patch"},
                  "caption": "Clean accuracy of undefended and defended DeiT-S on the full "
                             "evaluation set and on the patch/combined prefix."},
    "t02_main": {"exp_ids": [EXP["E2"]], "attacks": MAIN_ATTACKS,
                 "caption": "Robust accuracy, ASR (all images and initially correct images) and gap, "
                            "with 95\\% paired-bootstrap CIs."},
    "t02c_main_tests": {"family": "main",
                        "caption": "Paired differences in robust accuracy between defenses "
                                   "(exact McNemar, Holm-corrected within dataset)."},
    "t03_efficiency": {"exp_ids": [EXP["E3"]], "caption": "Edge efficiency of DeiT-S on a T4."},
    "t04a_grad_cosine": {"exp_ids": [EXP["E4a"]],
                         "caption": "Input-gradient agreement between the bitsandbytes model and its "
                                    "fp32 fake-quant twin."},
    "t04b_pgd_loss": {"exp_ids": [EXP["E4b"]], "caption": "PGD loss trajectories (per-step CE)."},
    "t04c_transfer": {"exp_ids": [EXP["E4c"]], "whitebox": {"exp_id": EXP["E2"]},
                      "caption": "Transfer attack vs white-box attack."},
    "t04d_logits": {"exp_ids": [EXP["E4d"]], "caption": "FP32 vs quantized logits (undefended)."},
    "t05_eps_sweep": {"exp_ids": [EXP["E5"]], "caption": "Robust accuracy vs $\\epsilon$."},
    "t06_patch_fixed": {"exp_ids": [EXP["E6"]], "random_ref": {"exp_id": EXP["E2"], "attack": "patch"},
                        "variant": "patch_fixed_vs_random",
                        "caption": "Fixed-location vs random-location patch."},
    "t07_combined": {"exp_ids": [EXP["E7"]], "caption": "Combined attack at all precisions."},
    "t08_co_ablation": {"exp_ids": [EXP["T1_train"]],
                        # Variant (c) = FGSM-RS + 50 % mixing = the paper recipe, i.e. the R0 AT runs
                        # themselves (same config and seed; R0 logs the same per-epoch held-out
                        # metrics), so it is not trained twice. Only R0 runs WITHOUT recipe overrides.
                        "variant_c": {"exp_id": EXP["R0"], "dataset": "imagenette", "defense": "at",
                                      "precision": ["fp32", "int8"], "recipe": MAIN_RECIPE},
                        "variant_c_label": "T1c_fgsmrs_mix (= R0 paper recipe)",
                        "caption": "Catastrophic-overfitting ablation: held-out metrics per epoch. "
                                   "Variant (c) is the R0 paper-recipe AT run."},
    "t09_robust_teacher": {"variant": "robust_vs_clean_teacher", "a_label": "Clean teacher",
                           "b_label": "Robust teacher",
                           "caption": "AT+KD with a clean vs a robust teacher."},
    "t10_pgd_at": {"variant": "pgd_at_vs_fgsm_at", "a_label": "FGSM-RS AT", "b_label": "PGD AT",
                   "caption": "FGSM-RS adversarial training vs PGD adversarial training."},
    "t11_seeds": {"exp_ids": [EXP["E2"], EXP["T4_eval"]], "attacks": MAIN_ATTACKS,
                  "caption": "Mean $\\pm$ std (ddof=1) over training seeds."},
    "t12_config": {"caption": "Configuration values actually used (from saved metrics.json config blocks)."},
}

# Per-table config keys allowed to differ between the runs of ONE cell (regex on dotted key).
CELL_CONFIG_MAY_DIFFER: dict[str, list[str]] = {
    "*": [r"(^|\.)seeds?\.", r"train_seed", r"attack_seed", r"(^|\.)smoke", r"timestamp", r"_utc$"],
    "t09_robust_teacher": [r"teacher", r"recipe"],
    "t10_pgd_at": [r"train_attack", r"recipe", r"pgd_at"],
    "t06_patch_fixed": [r"patch", r"fixed_offset"],
    "t08_co_ablation": [r".*"],   # T1 variants differ by design (recipe overrides)
}
# Config keys ignored everywhere (paths and machine-specific values).
CONFIG_IGNORE = [r"(^|\.)paths\.", r"_dir$", r"wnids", r"root_env", r"finetuned_base$",
                 r"(^|\.)git\.", r"(^|\.)run_name$", r"(^|\.)exp_id$", r"last_epoch_record",
                 r"(^|\.)signature\.", r"dequantize_report", r"loader_generator", r"_utc$",
                 r"hostname", r"(^|\.)pid$", r"wall"]

NOTE_TEXT = {
    "missing": "not run / missing (no metrics.json for this cell).",
    "nokey": "the run exists but its metrics.json has no value for this column.",
    "failed": "run failed (failed.json present, no metrics.json).",
    "dup": "several runs match this cell; the most recent is shown and all are listed in provenance.json.",
    "noci": "no bootstrap CI for this cell in E8_stats/stats.json (run scripts/stats.py).",
    "nopreds": "preds.npz missing, value cannot be recomputed on the prefix.",
    "noref": "no E2_main patch run for this dataset, so the prefix cannot be verified.",
    "prefix_mismatch": "first-N indices of the full-set run differ from the patch run's indices.",
    "nostats": "E8_stats/stats.json not found: run scripts/stats.py first.",
    "subset_diff": "transfer and white-box runs use different image subsets; not compared.",
    "fewseeds": "fewer seeds than designed are available; n is shown.",
    "masking": "transfer ASR exceeds white-box ASR: possible gradient masking.",
    "cfgdiff": "the runs behind this cell disagree on a saved config value (see provenance.json).",
    "na": "not applicable.",
    "src_unrecorded": "white-box reference = E2_main "
                      f"{TRANSFER_WHITEBOX_DEFAULT.upper()} on the target (scripts/evaluate.py crafts transfer "
                      "examples with the same torchattacks PGD on the source model).",
}
FLAG_SYMBOLS = {"masking": "\\dagger", "cfgdiff": "\\ddagger"}
FLAG_MD = {"masking": "†", "cfgdiff": "‡"}


# ── Table model ───────────────────────────────────────────────────────────────

@dataclass
class Cell:
    """One table cell: display text + the runs it came from + footnote codes."""
    text: str
    runs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    value: Any = None
    extra: dict = field(default_factory=dict)


@dataclass
class Table:
    """A table: header, label columns, rows of Cells, footnotes."""
    key: str
    caption: str
    header: list[str]
    n_label: int
    rows: list[list[Cell]] = field(default_factory=list)
    note_order: list[str] = field(default_factory=list)
    extra_notes: dict = field(default_factory=dict)
    exp_ids: list[str] = field(default_factory=list)   # exp_ids that feed it (failed-vs-missing check)

    def add(self, cells: list[Cell | str]) -> None:
        """Append a row; plain strings become label cells."""
        row = [c if isinstance(c, Cell) else Cell(str(c)) for c in cells]
        assert len(row) == len(self.header), (self.key, len(row), len(self.header))
        for c in row:
            for n in c.notes:
                if n not in self.note_order:
                    self.note_order.append(n)
        self.rows.append(row)

    def register(self, code: str, text: str) -> None:
        """Add a free-text footnote shown under the table."""
        self.extra_notes[code] = text
        if code not in self.note_order:
            self.note_order.append(code)

    def symbol(self, code: str, md: bool = False) -> str:
        """Footnote symbol of `code` (letters for notes, daggers for flags)."""
        if code in FLAG_SYMBOLS:
            return FLAG_MD[code] if md else FLAG_SYMBOLS[code]
        letters = [c for c in self.note_order if c not in FLAG_SYMBOLS]
        i = letters.index(code)
        return chr(ord("a") + i) if i < 26 else f"n{i}"

    def note_text(self, code: str) -> str:
        """Text of a footnote."""
        return self.extra_notes.get(code) or NOTE_TEXT.get(code, code)


def _int_eq(v: Any, s: Any) -> bool:
    """Integer equality tolerant to 42 / 42.0 / "42"."""
    try:
        return int(float(v)) == int(float(s))
    except (TypeError, ValueError):
        return False


def _itxt(v: Any) -> str:
    """Integer-valued number as text (3925.0 → '3925'); '—' if missing."""
    if ri.is_missing(v):
        return "—"
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else str(v)
    except (TypeError, ValueError):
        return str(v)


def _jsonable(v: Any) -> Any:
    """numpy scalars → Python scalars for provenance.json."""
    return v.item() if isinstance(v, np.generic) else v


def L(v: Any) -> str:
    """Display label."""
    return LABELS.get(v, str(v)) if not ri.is_missing(v) else "—"


# Unicode used in cell/header text → LaTeX that compiles under pdflatex.
UNICODE_TEX = {"±": r"$\pm$", "Δ": r"$\Delta$", "‖": r"$\|$", "→": r"$\to$", "−": "-",
               "ε": r"$\epsilon$", "×": r"$\times$", "∞": r"$\infty$", "≥": r"$\geq$",
               "≤": r"$\leq$", "|": r"$|$"}


def _tex_escape(s: str) -> str:
    """Escape LaTeX specials in plain text (text that already contains $...$ math
    is kept as written), then map the Unicode symbols of UNICODE_TEX."""
    if "$" not in s:
        s = (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
              .replace("#", "\\#").replace("_", "\\_"))
    for u, tex in UNICODE_TEX.items():
        s = s.replace(u, tex)
    return s


def render_tex(t: Table) -> str:
    """booktabs LaTeX in the style of utils/paper_figures.py table1."""
    colspec = "l" * t.n_label + "r" * (len(t.header) - t.n_label)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{" + t.caption + "}", r"\label{tab:" + t.key + "}", r"\small",
             r"\begin{tabular}{" + colspec + "}", r"\toprule",
             " & ".join(_tex_escape(h) for h in t.header) + r" \\ \midrule"]
    prev: list[str] | None = None
    for row in t.rows:
        labels = [c.text for c in row[:t.n_label]]
        if prev is not None and t.n_label and labels[0] != prev[0]:
            lines.append(r"\midrule")
        out = []
        for j, c in enumerate(row):
            txt = c.text
            if j < t.n_label and prev is not None and labels[:j + 1] == prev[:j + 1]:
                txt = ""
            txt = _tex_escape(txt)
            sup = ",".join(t.symbol(n) for n in c.notes)
            if sup:
                txt += r"$^{" + sup + "}$" if any(n in FLAG_SYMBOLS for n in c.notes) \
                    else r"\textsuperscript{" + sup + "}"
            out.append(txt)
        lines.append(" & ".join(out) + r" \\")
        prev = labels
    lines += [r"\bottomrule", r"\end{tabular}"]
    if t.note_order:
        lines.append(r"\par\smallskip{\footnotesize")
        for code in t.note_order:
            s = t.symbol(code)
            s = f"${s}$" if code in FLAG_SYMBOLS else r"\textsuperscript{" + s + "}"
            lines.append(s + "~" + _tex_escape(t.note_text(code)) + r"\par")
        lines.append("}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def render_md(t: Table) -> str:
    """Markdown pipe table + footnotes."""
    lines = [f"**{t.key}** — {t.caption.replace(chr(92), '')}", "",
             "| " + " | ".join(t.header) + " |",
             "|" + "|".join([":--"] * t.n_label + ["--:"] * (len(t.header) - t.n_label)) + "|"]
    for row in t.rows:
        out = []
        for c in row:
            sup = ",".join(t.symbol(n, md=True) for n in c.notes)
            out.append(c.text + (f" ^{sup}" if sup else ""))
        lines.append("| " + " | ".join(out) + " |")
    if t.note_order:
        lines.append("")
        for code in t.note_order:
            lines.append(f"- {t.symbol(code, md=True)}: {t.note_text(code)}")
    return "\n".join(lines) + "\n"


# ── Context: index, stats, selection helpers ─────────────────────────────────

class Ctx:
    """Everything the builders read: the results index and E8 stats."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.df_all = ri.build_index(root)
        self.ok = ri.ok_runs(self.df_all)                 # smoke excluded
        self.ev = ri.eval_runs(self.df_all)               # smoke excluded
        self.by_rel = {r["run_rel"]: r for _, r in self.df_all.iterrows()}
        with open(_ROOT / "configs" / "revision.yaml", "r", encoding="utf-8") as f:
            rev = yaml.safe_load(f)
        self.main_seed = rev["seeds"]["train_seed"]
        sp = root / EXP["E8"] / "stats.json"
        self.stats_present = sp.is_file()
        self.stats: dict = {}
        if self.stats_present:
            with open(sp, "r", encoding="utf-8") as f:
                self.stats = json.load(f)
        self.run_stats = {(e["run"], e["rule"]): e for e in self.stats.get("runs", [])}
        self.comps = self.stats.get("comparisons", [])

    # selection
    def select(self, base: pd.DataFrame, filters: dict, main_model: bool = True,
               require_seed: bool = False) -> pd.DataFrame:
        """Rows of `base` matching canonical `filters`; when `main_model`, defended
        rows must have a RECORDED recipe == MAIN_RECIPE (slim checkpoint meta), a
        non-legacy checkpoint format, an exp_id other than E2_legacy, and
        MAIN_TRAIN_SEED (or an unrecorded seed unless require_seed). July/legacy
        checkpoints therefore never reach a main table."""
        rows = ri.find(base, where=filters)
        if main_model and len(rows):
            dfn = rows["defense"].astype(str)
            fmt = rows["ckpt_format"] if "ckpt_format" in rows.columns else pd.Series(None, index=rows.index)
            not_legacy = (fmt.map(lambda v: ri.is_missing(v) or not str(v).startswith("legacy"))
                          & (rows["exp_id"].astype(str) != EXP["E2_legacy"]))
            rec_ok = rows["recipe"].map(lambda v: not ri.is_missing(v) and v == MAIN_RECIPE) & not_legacy
            if require_seed:
                seed_ok = rows["train_seed"].map(lambda v: not ri.is_missing(v))
            else:
                seed_ok = rows["train_seed"].map(
                    lambda v: ri.is_missing(v) or _int_eq(v, self.main_seed))
            rows = rows[(dfn == "none") | (rec_ok & seed_ok)]
        return rows

    def pick(self, t: Table, base: pd.DataFrame, filters: dict, exp_ids: list[str] | None = None,
             **kw: Any) -> tuple[pd.Series | None, list[str], list[str]]:
        """(row, all matching run_rels, notes) for a cell; notes = missing/failed/dup.
        A missing cell is "failed" only if a failed.json run of the same exp_id(s)
        (`exp_ids`, default t.exp_ids) matches `filters`."""
        rows = self.select(base, filters, **kw)
        row, rels = ri.pick_latest(rows)
        if row is None:
            ff = dict(filters)
            exps = exp_ids or t.exp_ids
            if exps:
                ff["exp_id"] = list(exps)
            return None, [], [ri.failure_reason(self.df_all, ff)]
        return row, rels, (["dup"] if len(rels) > 1 else [])

    def stat(self, rel: str, rule: str) -> dict | None:
        """E8 per-run entry."""
        return self.run_stats.get((rel, rule))


def missing_cells(n: int, notes: list[str], runs: list[str] | None = None) -> list[Cell]:
    """n '—' cells with the same footnotes."""
    return [Cell("—", runs=list(runs or []), notes=list(notes)) for _ in range(n)]


def fnum(v: Any, nd: int = 3) -> str:
    """Number with nd decimals or '—'."""
    return ri.fmt_float(v, nd)


def ci_cell(ctx: Ctx, row: pd.Series, rels: list[str], notes: list[str], value: Any,
            metric: str, rule: str, nd: int = 3) -> Cell:
    """'value [lo, hi]' with the CI from E8 stats; '—' when value missing."""
    if ri.is_missing(value):
        st = ctx.stat(row["run_rel"], rule)
        if st and isinstance(st.get(metric), dict):
            value = st[metric].get("value")
    if ri.is_missing(value):
        return Cell("—", runs=rels, notes=notes + ["nokey"])
    st = ctx.stat(row["run_rel"], rule)
    ci = (st or {}).get(metric, {}).get("ci") if st else None
    if ci and None not in ci:
        return Cell(f"{fnum(value, nd)} [{fnum(ci[0], nd)}, {fnum(ci[1], nd)}]", runs=rels,
                    notes=list(notes), value=value, extra={"ci": ci})
    return Cell(fnum(value, nd), runs=rels, notes=notes + ["noci"], value=value)


def metric_value(row: pd.Series, metric: str, rule: str) -> Any:
    """metrics.json value for `metric` under prediction `rule` (r10 → restrict10.*)."""
    return row.get(metric if rule == "full" else f"r10_{metric}")


# ── Table builders ────────────────────────────────────────────────────────────

def _prefix_acc(ctx: Ctx, row: pd.Series, rule: str) -> tuple[Any, list[str], str | None, int | None]:
    """Clean accuracy on the first N images of the full-set run, N = the patch
    run's subset size, ONLY if those N indices equal the patch run's indices."""
    z = ri.run_preds(row)
    if z is None or "indices" not in z:
        return None, [], "nopreds", None
    spec = SPEC["t01_clean"]["prefix_ref"]
    refs = ri.find(ctx.ev, where={**spec, "dataset": row.get("dataset")})
    if not len(refs):
        return None, [], "noref", None
    same = ri.find(refs, precision=row.get("precision"), defense=row.get("defense"))
    ref, _ = ri.pick_latest(same if len(same) else refs)
    zr = ri.run_preds(ref)
    if zr is None or "indices" not in zr:
        return None, [ref["run_rel"]], "noref", None
    P = int(zr["indices"].size)
    idx = z["indices"].reshape(-1)
    if idx.size < P or not np.array_equal(idx[:P], zr["indices"].reshape(-1)):
        return None, [ref["run_rel"]], "prefix_mismatch", P
    ck = ri.PRED_RULES[rule][0]
    if ck not in z:
        return None, [ref["run_rel"]], "nopreds", P
    acc = float(np.mean(z[ck].reshape(-1)[:P] == z["labels"].reshape(-1)[:P]))
    return acc, [ref["run_rel"]], None, P


def t01_clean(ctx: Ctx, rule: str = "full") -> Table:
    """E1: clean accuracy, full set and patch prefix."""
    sp = SPEC["t01_clean"]
    hdr = ["Dataset", "Precision"]
    for d in DEFENSES:
        hdr += [f"{L(d)} full", f"{L(d)} prefix"]
    key = "t01_clean" + ("" if rule == "full" else "_r10")
    cap = sp["caption"] + ("" if rule == "full" else " Imagenette, argmax over the 10 Imagenette logits.")
    t = Table(key, cap, hdr, 2)
    t.exp_ids = list(sp["exp_ids"])
    base = ri.find(ctx.ok, exp_id=sp["exp_ids"])
    Ps: set = set()
    for ds in (DATASETS if rule == "full" else ["imagenette"]):
        for p in PRECISIONS:
            cells: list[Cell | str] = [L(ds), L(p)]
            for d in DEFENSES:
                row, rels, notes = ctx.pick(t, base, {"dataset": ds, "precision": p, "defense": d})
                if row is None:
                    cells += missing_cells(2, notes)
                    continue
                full = metric_value(row, "clean_acc", rule)
                if ri.is_missing(full):
                    st = ctx.stat(row["run_rel"], rule)
                    full = (st or {}).get("clean_acc", {}).get("value") if st else None
                cells.append(Cell(fnum(full), runs=rels, notes=list(notes) + ([] if not ri.is_missing(full) else ["nokey"]), value=full))
                acc, ref_rels, why, P = _prefix_acc(ctx, row, rule)
                if P:
                    Ps.add(P)
                if why:
                    cells.append(Cell("—", runs=rels + ref_rels, notes=list(notes) + [why]))
                else:
                    cells.append(Cell(fnum(acc), runs=rels + ref_rels, notes=list(notes), value=acc))
            t.add(cells)
    if Ps:
        t.register("prefix_n", "prefix = first N images of the full-set run's legacy-permutation order, "
                   f"verified equal to the E2_main patch run's indices; N = {sorted(Ps)}.")
    return t


def t02_main(ctx: Ctx, rule: str = "full") -> Table:
    """E2: robust accuracy / ASR / gap with bootstrap CIs."""
    sp = SPEC["t02_main"]
    hdr = ["Dataset", "Precision", "Defense", "Attack", "n", "Clean", "Robust [95% CI]",
           "ASR [95% CI]", "ASR|correct [95% CI]", "Gap [95% CI]"]
    key = "t02_main" + ("" if rule == "full" else "_r10")
    cap = sp["caption"] + ("" if rule == "full" else " Imagenette, argmax over the 10 Imagenette logits.")
    t = Table(key, cap, hdr, 4)
    t.exp_ids = list(sp["exp_ids"])
    base = ri.find(ctx.ev, exp_id=sp["exp_ids"])
    for ds in (DATASETS if rule == "full" else ["imagenette"]):
        for p in PRECISIONS:
            for d in DEFENSES:
                for a in sp["attacks"]:
                    row, rels, notes = ctx.pick(t, base, {"dataset": ds, "precision": p, "defense": d, "attack": a})
                    lab = [L(ds), L(p), L(d), L(a)]
                    if row is None:
                        t.add(lab + missing_cells(6, notes))
                        continue
                    t.add(lab + metric_cells(ctx, row, rels, notes, rule))
    return t


def metric_cells(ctx: Ctx, row: pd.Series, rels: list[str], notes: list[str], rule: str) -> list[Cell]:
    """n, clean, robust/asr_all/asr_on_correct/gap with CIs for one eval run."""
    n = row.get("n_images")
    clean = metric_value(row, "clean_acc", rule)
    if ri.is_missing(clean):
        st = ctx.stat(row["run_rel"], rule)
        clean = (st or {}).get("clean_acc", {}).get("value") if st else None
    out = [Cell(str(int(n)) if not ri.is_missing(n) else "—", runs=rels, notes=list(notes), value=n),
           Cell(fnum(clean), runs=rels, notes=list(notes) + ([] if not ri.is_missing(clean) else ["nokey"]),
                value=clean)]
    for m in ("robust_acc", "asr_all", "asr_on_correct", "gap"):
        out.append(ci_cell(ctx, row, rels, list(notes), metric_value(row, m, rule), m, rule))
    return out


def comparisons_table(ctx: Ctx, key: str, caption: str, select: Callable[[dict], bool],
                      a_label: str, b_label: str, rule: str = "full") -> Table:
    """Table of E8 paired comparisons selected by `select`."""
    hdr = ["Dataset", "Precision", "Defense", "Attack", "Comparison", "n", a_label, b_label,
           "Δ (b−a) [95% CI]", "McNemar b/c", "p", "p (Holm)"]
    t = Table(key, caption, hdr, 5)
    if not ctx.stats_present:
        t.add(["—"] * 5 + missing_cells(7, ["nostats"]))
        return t
    comps = [c for c in ctx.comps if c.get("rule") == rule and select(c)]
    if not comps:
        t.add(["—"] * 5 + missing_cells(7, ["missing"]))
        return t

    def order(c: dict) -> tuple:
        ix = lambda lst, v: lst.index(v) if v in lst else len(lst)  # noqa: E731
        return (ix(DATASETS, c.get("dataset")), ix(PRECISIONS, c.get("precision")),
                ix(DEFENSES, c.get("b_defense")), str(c.get("attack")), str(c.get("comparison")))
    for c in sorted(comps, key=order):
        runs = [c["a"], c["b"]]
        rd = c.get("robust_diff") or {}
        mc = c.get("mcnemar") or {}
        dlab = L(c.get("a_defense")) if c.get("a_defense") == c.get("b_defense") \
            else f"{L(c.get('a_defense'))}→{L(c.get('b_defense'))}"
        ci = rd.get("ci") or [None, None]
        notes: list[str] = []
        t.add([L(c.get("dataset")), L(c.get("precision")), dlab, L(c.get("attack")),
               str(c.get("comparison")),
               Cell(str(c.get("n")), runs=runs),
               Cell(fnum(c.get("robust_a")), runs=runs, value=c.get("robust_a")),
               Cell(fnum(c.get("robust_b")), runs=runs, value=c.get("robust_b")),
               Cell(f"{fnum(rd.get('value'))} [{fnum(ci[0])}, {fnum(ci[1])}]" if rd else "—",
                    runs=runs, value=rd.get("value"), notes=notes + ([] if rd else ["missing"])),
               Cell(f"{mc.get('b_a_right_b_wrong', '—')}/{mc.get('c_a_wrong_b_right', '—')}", runs=runs),
               Cell(_fp(mc.get("p")), runs=runs, value=mc.get("p")),
               Cell(_fp(c.get("p_holm")), runs=runs, value=c.get("p_holm"))])
    if any(c.get("notes") for c in comps):
        t.register("pairnotes", "some pairs matched with an unrecorded train-identity field "
                   "(see E8_stats/stats.json `notes`).")
    return t


def _fp(p: Any) -> str:
    """p-value format."""
    if ri.is_missing(p):
        return "—"
    p = float(p)
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def t03_efficiency(ctx: Ctx) -> Table:
    """E3: memory, size, latency, throughput, module census."""
    sp = SPEC["t03_efficiency"]
    base = ri.find(ctx.ok, exp_id=sp["exp_ids"])
    if len(base) and "args.tf32" in base.columns:  # the table reports the default (TF32 off) runs
        base = base[base["args.tf32"].map(lambda v: not ri.truthy(v)).astype(bool)]
    mem_bs = sorted({int(m.group(1)) for c in base.columns
                     for m in [re.match(r"memory\.bs(\d+)\.peak_mb$", str(c))] if m})
    lat_b = _first_value(base, "latency.batch")
    thr_b = _first_value(base, "throughput.batch")
    hdr = (["Dataset", "Precision", "Defense", "Params (M)", "Trained by defense (M)", "Model mem (MB)",
            "state_dict (MB)"] + [f"Peak mem bs{b} (MB)" for b in mem_bs]
           + [f"Latency bs{lat_b or '?'} med/p90 (ms)", f"Throughput bs{thr_b or '?'} (img/s)",
              "Int8/NF4/fp32 Linear"])
    t = Table("t03_efficiency", sp["caption"], hdr, 3)
    t.exp_ids = list(sp["exp_ids"])
    for ds in DATASETS:
        for p in PRECISIONS:
            for d in DEFENSES:
                row, rels, notes = ctx.pick(t, base, {"dataset": ds, "precision": p, "defense": d})
                lab = [L(ds), L(p), L(d)]
                if row is None:
                    t.add(lab + missing_cells(len(hdr) - 3, notes))
                    continue
                g = row.get
                mk = lambda txt, v=None: Cell(txt, runs=rels, notes=list(notes), value=v)  # noqa: E731
                trained = "n/a" if d == "none" else _scaled(g("trainable_elements_in_training"), 1e6, 3)
                cells = [mk(_scaled(g("params.total"), 1e6, 2)), mk(trained),
                         mk(_scaled(g("params.total_bytes"), 2 ** 20, 1)),
                         mk(_scaled(g("state_dict_bytes"), 2 ** 20, 1))]
                cells += [mk(fnum(g(f"memory.bs{b}.peak_mb"), 1)) for b in mem_bs]
                cells.append(mk(f"{fnum(g('latency.median_ms'), 2)} / {fnum(g('latency.p90_ms'), 2)}"))
                cells.append(mk(fnum(g("throughput.images_per_s"), 1)))
                cells.append(mk("/".join(str(int(g(k))) if not ri.is_missing(g(k)) else "—" for k in
                                         ("census.Linear8bitLt", "census.Linear4bit", "census.Linear"))))
                t.add(lab + cells)
    t.register("mem", "Model mem = parameters + buffers + bitsandbytes quantisation state "
               "(models/loader.py:count_params); peak mem = torch.cuda.max_memory_allocated including weights.")
    return t


def _first_value(df: pd.DataFrame, col: str) -> Any:
    """First non-missing value of a column (header annotation only)."""
    if col not in df.columns:
        return None
    for v in df[col]:
        if not ri.is_missing(v):
            return int(v) if isinstance(v, (int, float)) else v
    return None


def _scaled(v: Any, div: float, nd: int) -> str:
    """v/div formatted, '—' if missing."""
    return "—" if ri.is_missing(v) else f"{float(v) / div:.{nd}f}"


def t04a_cosine(ctx: Ctx) -> Table:
    """E4a: cosine / sign agreement / zero and non-finite gradient fractions."""
    sp = SPEC["t04a_grad_cosine"]
    base = ri.find(ctx.ok, exp_id=sp["exp_ids"])
    hdr = ["Dataset", "Precision", "Defense", "n", "cos median", "cos p05", "cos min",
           "sign agree (median)", "zero frac (bnb)", "zero frac (twin)", "non-finite frac (bnb)",
           "top-1 agree"]
    t = Table("t04a_grad_cosine", sp["caption"], hdr, 3)
    t.exp_ids = list(sp["exp_ids"])
    for ds in DATASETS:
        for p in ["int8", "int4"]:
            for d in DEFENSES:
                row, rels, notes = ctx.pick(t, base, {"dataset": ds, "precision": p, "defense": d})
                lab = [L(ds), L(p), L(d)]
                if row is None:
                    t.add(lab + missing_cells(len(hdr) - 3, notes))
                    continue
                g = row.get
                mk = lambda k: Cell(fnum(g(k)), runs=rels, notes=list(notes), value=g(k))  # noqa: E731
                t.add(lab + [Cell(_itxt(g("n_images")), runs=rels, notes=list(notes)),
                             mk("summary.cos.median"), mk("summary.cos.p05"), mk("summary.cos.min"),
                             mk("summary.sign_agree.median"), mk("summary.zero_frac_q.mean"),
                             mk("summary.zero_frac_t.mean"), mk("summary.nonfinite_frac_q.mean"),
                             mk("summary.top1_agree")])
    return t


def t04b_pgdloss(ctx: Ctx) -> Table:
    """E4b: PGD loss monotonicity."""
    sp = SPEC["t04b_pgd_loss"]
    base = ri.find(ctx.ok, exp_id=sp["exp_ids"])
    hdr = ["Dataset", "Precision", "Defense", "Model", "n", "steps", "frac non-decreasing",
           "mean # decreasing steps", "frac final>start", "mean CE start", "mean CE final",
           "robust acc (final iterate)"]
    t = Table("t04b_pgd_loss", sp["caption"], hdr, 4)
    t.exp_ids = list(sp["exp_ids"])
    twin_col = base["on_twin"].map(ri.truthy) if "on_twin" in base.columns else pd.Series(False, index=base.index)
    variants = [False] + ([True] if bool(twin_col.any()) else [])
    for ds in DATASETS:
        for p in PRECISIONS:
            for d in DEFENSES:
                for tw in variants:
                    sub = base[twin_col == tw]
                    row, rels, notes = ctx.pick(t, sub, {"dataset": ds, "precision": p, "defense": d})
                    lab = [L(ds), L(p), L(d), "fp32 twin" if tw else "as deployed"]
                    if row is None:
                        t.add(lab + missing_cells(len(hdr) - 4, notes))
                        continue
                    g = row.get
                    mk = lambda k: Cell(fnum(g(k)), runs=rels, notes=list(notes), value=g(k))  # noqa: E731
                    t.add(lab + [Cell(_itxt(g("n_images")), runs=rels, notes=list(notes)),
                                 Cell(_itxt(g("attack_params.steps")), runs=rels, notes=list(notes)),
                                 mk("summary.frac_non_decreasing"), mk("summary.mean_decreasing_steps"),
                                 mk("summary.frac_final_gt_start"), mk("summary.mean_loss_start"),
                                 mk("summary.mean_loss_final"), mk("summary.robust_acc_final")])
    t.register("sign", "PGD with sign steps and projection need not increase the loss monotonically; "
               "a step counts as decreasing if CE drops by more than the relative tolerance stored in metrics.json.")
    return t


def t04d_logits(ctx: Ctx) -> Table:
    """E4d: FP32 vs quantized logits."""
    sp = SPEC["t04d_logits"]
    base = ri.find(ctx.ok, exp_id=sp["exp_ids"])
    hdr = ["Dataset", "Quantized", "n", "max |Δlogit|", "mean |Δlogit|", "top-1 agree",
           "KL(FP32‖Q)", "clean FP32", "clean Q"]
    t = Table("t04d_logits", sp["caption"], hdr, 2)
    t.exp_ids = list(sp["exp_ids"])
    found = {v for v in base["precision"] if not ri.is_missing(v)} if len(base) else set()
    qs = ["int8"] + sorted(found - {"int8"})   # E4d design: FP32 vs INT8; other runs shown if present
    for ds in DATASETS:
        for q in qs:
            row, rels, notes = ctx.pick(t, base, {"dataset": ds, "precision": q}, main_model=False)
            lab = [L(ds), L(q)]
            if row is None:
                t.add(lab + missing_cells(len(hdr) - 2, notes))
                continue
            g = row.get
            mk = lambda k, nd=3: Cell(fnum(g(k), nd), runs=rels, notes=list(notes), value=g(k))  # noqa: E731
            t.add(lab + [Cell(_itxt(g("n_images")), runs=rels, notes=list(notes)),
                         mk("logits.max_abs_diff", 4), mk("logits.mean_abs_diff", 4), mk("logits.top1_agree"),
                         mk("logits.kl_mean", 5), mk("clean_acc_a"), mk("clean_acc_b")])
    return t


def t04c_transfer(ctx: Ctx) -> Table:
    """E4c: transfer ASR vs white-box ASR, † when transfer > white-box."""
    sp = SPEC["t04c_transfer"]
    base = ri.find(ctx.ev, exp_id=sp["exp_ids"])
    hdr = ["Dataset", "Target", "Defense", "Source", "n", "Transfer robust", "Transfer ASR",
           "White-box ASR", "White-box attack"]
    t = Table("t04c_transfer", sp["caption"], hdr, 4)
    t.exp_ids = list(sp["exp_ids"])
    base = ctx.select(base, {})
    if len(base):  # the source's own white-box PGD run dir (evaluate.py) is not a transfer row
        base = base[base["transfer_white_box"].map(lambda v: not ri.truthy(v)).astype(bool)]
    if not len(base):
        t.add(["—"] * 4 + missing_cells(5, ["missing"]))
        return t
    wb_base = ri.find(ctx.ev, where=sp["whitebox"])
    groups: dict[tuple, list[str]] = {}
    for _, r in base.iterrows():
        sd = r.get("source_defense")
        sd = ri.DEFENSE_ALIASES.get(str(sd).lower(), sd) if isinstance(sd, str) else sd
        src = f"{L(r.get('source_precision'))} {L(sd)}".strip()
        groups.setdefault((r.get("dataset"), r.get("precision"), r.get("defense"), src), []).append(r["run_rel"])

    def order(k: tuple) -> tuple:
        ix = lambda lst, v: lst.index(v) if v in lst else len(lst)  # noqa: E731
        return (ix(DATASETS, k[0]), ix(PRECISIONS, k[1]), ix(DEFENSES, k[2]), k[3])
    for k in sorted(groups, key=order):
        rows = ri.find(base, run_rel=groups[k])
        row, rels = ri.pick_latest(rows)
        notes = ["dup"] if len(rels) > 1 else []
        src_att = row.get("source_attack")
        if ri.is_missing(src_att):
            src_att = TRANSFER_WHITEBOX_DEFAULT
            notes = notes + ["src_unrecorded"]
        wb_f = {"dataset": k[0], "precision": k[1], "defense": k[2], "attack": src_att}
        if not ri.is_missing(row.get("ckpt_sha")):  # same defended checkpoint as the transfer target
            wb_f["ckpt_sha"] = row.get("ckpt_sha")
        wb, wb_rels, wb_notes = ctx.pick(t, wb_base, wb_f, exp_ids=[sp["whitebox"]["exp_id"]])
        lab = [L(k[0]), L(k[1]), L(k[2]), k[3]]
        cells = [Cell(_itxt(row.get("n_images")), runs=rels, notes=list(notes)),
                 Cell(fnum(row.get("robust_acc")), runs=rels, notes=list(notes), value=row.get("robust_acc"))]
        tasr = row.get("asr_all")
        if wb is None:
            cells += [Cell(fnum(tasr), runs=rels, notes=list(notes), value=tasr),
                      Cell("—", runs=[], notes=wb_notes), Cell(L(src_att))]
        else:
            same = (not ri.is_missing(row.get("subset_sha")) and row.get("subset_sha") == wb.get("subset_sha"))
            flag = []
            if not same:
                flag = ["subset_diff"]
            elif not ri.is_missing(tasr) and not ri.is_missing(wb.get("asr_all")) \
                    and float(tasr) > float(wb.get("asr_all")):
                flag = ["masking"]
            cells += [Cell(fnum(tasr), runs=rels + wb_rels, notes=list(notes) + flag, value=tasr),
                      Cell(fnum(wb.get("asr_all")), runs=wb_rels, notes=list(wb_notes), value=wb.get("asr_all")),
                      Cell(L(src_att))]
        t.add(lab + cells)
    return t


def t05_sweep(ctx: Ctx) -> tuple[Table, dict]:
    """E5: robust accuracy vs eps; returns (table, series for the figure)."""
    sp = SPEC["t05_eps_sweep"]
    base = ctx.select(ri.find(ctx.ev, exp_id=sp["exp_ids"]), {})
    # One RAW stored value per distinct eps (rounded only to deduplicate): the raw value is what
    # ctx.pick compares with np.isclose(rtol=1e-6), and a rounded 1/255 would not match it.
    eps_vals = (sorted({round(float(v), 7): float(v) for v in base["eps"] if not ri.is_missing(v)}.values())
                if len(base) else [])
    attacks = sorted({a for a in base["attack"] if not ri.is_missing(a)}) if len(base) else []
    if eps_vals:
        hdr = ["Dataset", "Precision", "Defense", "Attack"] + \
              [f"ε={round(e * 255, 2):g}/255" for e in eps_vals]
    else:
        hdr = ["Dataset", "Precision", "Defense", "Attack", "ε"]
    t = Table("t05_eps_sweep", sp["caption"], hdr, 4)
    t.exp_ids = list(sp["exp_ids"])
    series: dict = {}
    if not eps_vals:
        t.add(["—"] * 4 + missing_cells(1, ["missing"]))
        return t, series
    for ds in DATASETS:
        for p in PRECISIONS:
            for d in DEFENSES:
                for a in attacks:
                    cells: list[Cell | str] = [L(ds), L(p), L(d), L(a)]
                    for e in eps_vals:
                        row, rels, notes = ctx.pick(t, base, {"dataset": ds, "precision": p,
                                                              "defense": d, "attack": a, "eps": e})
                        if row is None:
                            cells += missing_cells(1, notes)
                            continue
                        v = row.get("robust_acc")
                        cells.append(Cell(fnum(v), runs=rels, notes=list(notes), value=v))
                        st = ctx.stat(row["run_rel"], "full")
                        ci = (st or {}).get("robust_acc", {}).get("ci") if st else None
                        if not ri.is_missing(v):
                            series.setdefault((a, ds, p, d), []).append((e, float(v), ci))
                    t.add(cells)
    return t, series


def fig_eps_sweep(series: dict, out_dir: Path) -> list[str]:
    """Robust accuracy vs eps figure (rows = attacks, cols = datasets)."""
    if not series:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    attacks = sorted({k[0] for k in series})
    dss = [d for d in DATASETS if any(k[1] == d for k in series)]
    fig, axes = plt.subplots(len(attacks), len(dss), figsize=(4.2 * len(dss), 3.3 * len(attacks)),
                             squeeze=False)
    for i, a in enumerate(attacks):
        for j, ds in enumerate(dss):
            ax = axes[i][j]
            for (aa, dd, p, d), pts in sorted(series.items()):
                if aa != a or dd != ds:
                    continue
                pts = sorted(pts, key=lambda q: q[0])
                x = [e * 255 for e, _, _ in pts]
                y = [v for _, v, _ in pts]
                lo = [v - ci[0] if ci and ci[0] is not None else 0 for _, v, ci in pts]
                hi = [ci[1] - v if ci and ci[1] is not None else 0 for _, v, ci in pts]
                ax.errorbar(x, y, yerr=[lo, hi], color=COLORS.get(p), ls=LINESTYLES.get(d, "-"),
                            marker="o", ms=3, capsize=2, label=f"{L(p)} {L(d)}")
            ax.set_title(f"{L(ds)} — {L(a)}")
            ax.set_xlabel("ε (×1/255)")
            ax.set_ylabel("Robust accuracy")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=7, ncol=1, loc="upper right")
    fig.tight_layout()
    outs = []
    for ext in ("pdf", "png"):
        p = out_dir / f"fig_eps_sweep.{ext}"
        fig.savefig(str(p), dpi=300, bbox_inches="tight")
        outs.append(str(p))
    plt.close(fig)
    return outs


def t06_patch_fixed(ctx: Ctx) -> Table:
    """E6: fixed vs random patch location."""
    sp = SPEC["t06_patch_fixed"]
    fixed = ctx.select(ri.find(ctx.ev, exp_id=sp["exp_ids"]), {})
    rnd = ctx.select(ri.find(ctx.ev, where=sp["random_ref"]), {})
    hdr = ["Dataset", "Precision", "Defense", "n", "Random patch robust", "Fixed patch robust",
           "Δ (fixed−random) [95% CI]", "p (Holm)"]
    t = Table("t06_patch_fixed", sp["caption"], hdr, 3)
    t.exp_ids = list(sp["exp_ids"])
    comps = {(c["a"], c["b"]): c for c in ctx.comps
             if c.get("comparison") == sp["variant"] and c.get("rule") == "full"}
    for ds in DATASETS:
        for p in PRECISIONS:
            for d in DEFENSES:
                f = {"dataset": ds, "precision": p, "defense": d}
                ra, rels_a, na = ctx.pick(t, rnd, f, exp_ids=[sp["random_ref"]["exp_id"]])
                rb, rels_b, nb = ctx.pick(t, fixed, f)
                lab = [L(ds), L(p), L(d)]
                n_txt = _itxt(rb.get("n_images")) if rb is not None else "—"
                cells = [Cell(n_txt, runs=rels_b, notes=list(nb))]
                cells.append(Cell(fnum(ra.get("robust_acc")), runs=rels_a, notes=list(na), value=ra.get("robust_acc"))
                             if ra is not None else Cell("—", notes=na))
                cells.append(Cell(fnum(rb.get("robust_acc")), runs=rels_b, notes=list(nb), value=rb.get("robust_acc"))
                             if rb is not None else Cell("—", notes=nb))
                c = comps.get((ra["run_rel"], rb["run_rel"])) if ra is not None and rb is not None else None
                if c is None:
                    why = ["nostats"] if not ctx.stats_present else (["missing"] if ra is not None and rb is not None else [])
                    cells += [Cell("—", runs=rels_a + rels_b, notes=why), Cell("—", runs=rels_a + rels_b, notes=why)]
                else:
                    rd = c.get("robust_diff") or {}
                    ci = rd.get("ci") or [None, None]
                    cells += [Cell(f"{fnum(rd.get('value'))} [{fnum(ci[0])}, {fnum(ci[1])}]",
                                   runs=[c["a"], c["b"]], value=rd.get("value")),
                              Cell(_fp(c.get("p_holm")), runs=[c["a"], c["b"]], value=c.get("p_holm"))]
                t.add(lab + cells)
    return t


def t07_combined(ctx: Ctx) -> Table:
    """E7: combined attack, all precisions and defenses."""
    sp = SPEC["t07_combined"]
    base = ctx.select(ri.find(ctx.ev, exp_id=sp["exp_ids"]), {})
    pcs = sorted({bool(ri.truthy(v)) for v in base["combined_project_clean"]}) if len(base) else []
    hdr = ["Dataset", "Precision", "Defense", "Budget", "n", "Clean", "Robust [95% CI]",
           "ASR [95% CI]", "ASR|correct [95% CI]", "Gap [95% CI]", "max L∞ (×1/255)"]
    t = Table("t07_combined", sp["caption"], hdr, 4)
    t.exp_ids = list(sp["exp_ids"])
    for ds in DATASETS:
        for p in PRECISIONS:
            for d in DEFENSES:
                for pc in (pcs or [None]):
                    f = {"dataset": ds, "precision": p, "defense": d}
                    sub = base if pc is None else base[base["combined_project_clean"].map(ri.truthy) == pc]
                    row, rels, notes = ctx.pick(t, sub, f)
                    blab = "—" if pc is None else ("proj. to clean" if pc else "paper (PGD around FGSM)")
                    lab = [L(ds), L(p), L(d), blab]
                    if row is None:
                        t.add(lab + missing_cells(7, notes))
                        continue
                    lmax = row.get("max_linf_pixel")
                    t.add(lab + metric_cells(ctx, row, rels, notes, "full")
                          + [Cell(_scaled(lmax, 1 / 255, 2), runs=rels, notes=list(notes), value=lmax)])
    return t


def _variant_label(rows: pd.DataFrame, r: pd.Series) -> str:
    """Variant label of a train run: its deterministic run name (train_defense.py:
    <ds>_<prec>_<defense>_<recipe>[_override tags]_s<seed>) minus the
    ds/precision/defense prefix, e.g. "paper_nors_mix0_s42"; recipe if unparsable."""
    tok = str(r.get("run_name") or "").split("_")
    if len(tok) > 3 and tok[0] in ri.DATASET_ALIASES and tok[1] in PRECISIONS:
        return "_".join(tok[3:])
    return str(r.get("recipe")) if not ri.is_missing(r.get("recipe")) else str(r.get("run_name"))


def t08_co_ablation(ctx: Ctx, out_dir: Path) -> tuple[Table, list[str]]:
    """T1: per-epoch held-out metrics from epochs.jsonl; also the figure."""
    sp = SPEC["t08_co_ablation"]
    base = ri.find(ctx.ok, exp_id=sp["exp_ids"])
    base = base[base["kind"] == "train"] if len(base) else base
    # Variant (c): the R0 paper-recipe AT runs (main train seed, no recipe overrides).
    vc = ri.find(ctx.ok, where=sp["variant_c"])
    if len(vc):
        vc = vc[(vc["kind"] == "train")
                & vc["train_seed"].map(lambda v: _int_eq(v, ctx.main_seed))
                & vc["config"].map(lambda c: isinstance(c, dict) and not (c.get("overrides") or {}))]
    vc_rels = set(vc["run_rel"]) if len(vc) else set()
    base = pd.concat([base, vc]) if len(vc) else base
    hdr = ["Dataset", "Precision", "Defense", "Variant", "Epoch", "LR", "Train adv acc",
           "Hold-out clean", "Hold-out FGSM", "Hold-out PGD"]
    t = Table("t08_co_ablation", sp["caption"], hdr, 4)
    t.exp_ids = list(sp["exp_ids"]) + [sp["variant_c"]["exp_id"]]
    curves: dict = {}
    if not len(base):
        t.add(["—"] * 4 + missing_cells(6, ["missing"]))
        return t, []
    if vc_rels:
        t.register("variant_c", f"{sp['variant_c_label']}: read from the R0_train run itself "
                   f"({', '.join(sorted(vc_rels))}); variant (c) is not trained separately.")
    labels = {r["run_rel"]: (sp["variant_c_label"] if r["run_rel"] in vc_rels else _variant_label(base, r))
              for _, r in base.iterrows()}
    counts = pd.Series(list(labels.values())).value_counts()
    for rel in labels:
        if counts[labels[rel]] > 1:
            labels[rel] = f"{labels[rel]} [{ctx.by_rel[rel].get('run_name')}]"
    order = sorted(base.iterrows(), key=lambda kv: (
        DATASETS.index(kv[1].get("dataset")) if kv[1].get("dataset") in DATASETS else 9,
        PRECISIONS.index(kv[1].get("precision")) if kv[1].get("precision") in PRECISIONS else 9,
        DEFENSES.index(kv[1].get("defense")) if kv[1].get("defense") in DEFENSES else 9,
        labels[kv[1]["run_rel"]]))
    for _, r in order:
        rel = r["run_rel"]
        recs = ri.read_jsonl(r["epochs_path"]) if r.get("epochs_path") else []
        lab = [L(r.get("dataset")), L(r.get("precision")), L(r.get("defense")), labels[rel]]
        if not recs:
            t.add(lab + [Cell("—", runs=[rel], notes=["missing"])] * 6)
            continue
        for rec in recs:
            ev = lambda k: ri.epoch_value(rec, k)  # noqa: E731
            t.add(lab + [Cell(_itxt(ev("epoch")), runs=[rel]),
                         Cell(f"{float(ev('lr')):.2e}" if not ri.is_missing(ev("lr")) else "—", runs=[rel]),
                         Cell(fnum(ev("train_adv_acc")), runs=[rel], value=ev("train_adv_acc")),
                         Cell(fnum(ev("holdout_clean")), runs=[rel], value=ev("holdout_clean")),
                         Cell(fnum(ev("holdout_fgsm")), runs=[rel], value=ev("holdout_fgsm")),
                         Cell(fnum(ev("holdout_pgd")), runs=[rel], value=ev("holdout_pgd"))])
            gk = (r.get("dataset"), r.get("precision"), r.get("defense"))
            curves.setdefault(gk, {}).setdefault(labels[rel], []).append(
                (ev("epoch"), ev("holdout_clean"), ev("holdout_pgd")))
    return t, fig_co_ablation(curves, out_dir)


def fig_co_ablation(curves: dict, out_dir: Path) -> list[str]:
    """Hold-out clean (dashed) and PGD (solid) accuracy vs epoch, one panel per model."""
    if not curves:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(curves)
    ncol = min(3, len(keys))
    nrow = int(math.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for k, ax in zip(keys, axes.flat):
        for i, (lab, pts) in enumerate(sorted(curves[k].items())):
            pts = [q for q in pts if not ri.is_missing(q[0])]
            pts.sort(key=lambda q: float(q[0]))
            x = [float(q[0]) for q in pts]
            for j, ls in ((2, "-"), (1, "--")):
                y = [float(q[j]) if not ri.is_missing(q[j]) else np.nan for q in pts]
                ax.plot(x, y, ls=ls, marker="o", ms=3, color=cmap(i % 10),
                        label=f"{lab} {'PGD' if j == 2 else 'clean'}")
        ax.set_title(" / ".join(L(v) for v in k))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Hold-out accuracy")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    outs = []
    for ext in ("pdf", "png"):
        p = out_dir / f"fig_co_ablation.{ext}"
        fig.savefig(str(p), dpi=300, bbox_inches="tight")
        outs.append(str(p))
    plt.close(fig)
    return outs


def t11_seeds(ctx: Ctx) -> Table:
    """T4: mean ± std over training seeds (ddof=1), n shown."""
    sp = SPEC["t11_seeds"]
    base = ri.find(ctx.ev, exp_id=sp["exp_ids"])
    base = ctx.select(base, {}, require_seed=True)
    base = base[base["defense"].isin(["at", "at_kd"])] if len(base) else base
    hdr = ["Dataset", "Precision", "Defense", "Attack", "Seeds", "Clean mean ± std", "Robust mean ± std"]
    t = Table("t11_seeds", sp["caption"], hdr, 4)
    for ds in DATASETS:
        for p in PRECISIONS:
            for d in ["at", "at_kd"]:
                for a in sp["attacks"]:
                    rows = ri.find(base, dataset=ds, precision=p, defense=d, attack=a) if len(base) else base
                    lab = [L(ds), L(p), L(d), L(a)]
                    if not len(rows):
                        t.add(lab + missing_cells(3, [ri.failure_reason(ctx.df_all, {
                            "exp_id": sp["exp_ids"], "dataset": ds, "precision": p, "defense": d, "attack": a})]))
                        continue
                    # one run per seed (latest), attack configs must agree
                    per_seed: dict[int, pd.Series] = {}
                    dup = False
                    for s, g in rows.groupby(rows["train_seed"].map(lambda v: int(float(v)))):
                        r, rels = ri.pick_latest(g)
                        per_seed[int(s)] = r
                        dup |= len(rels) > 1
                    cfgs = {ri.attack_cfg_key(r) for r in per_seed.values()}
                    rels = [r["run_rel"] for r in per_seed.values()]
                    notes = (["dup"] if dup else [])
                    if len(cfgs) > 1:
                        t.register("seedcfg", "attack configurations differ across seeds; cell not aggregated.")
                        t.add(lab + missing_cells(3, notes + ["seedcfg"], rels))
                        continue
                    seeds = sorted(per_seed)
                    if sorted(set(seeds) & set(T4_EXPECTED_SEEDS)) != sorted(T4_EXPECTED_SEEDS):
                        notes.append("fewseeds")
                    cells = [Cell(f"{','.join(map(str, seeds))} (n={len(seeds)})", runs=rels, notes=list(notes))]
                    for m in ("clean_acc", "robust_acc"):
                        vals = [float(per_seed[s].get(m)) for s in seeds if not ri.is_missing(per_seed[s].get(m))]
                        if not vals:
                            cells.append(Cell("—", runs=rels, notes=notes + ["missing"]))
                        elif len(vals) == 1:
                            cells.append(Cell(f"{fnum(vals[0])} (n=1)", runs=rels, notes=list(notes), value=vals[0]))
                        else:
                            mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
                            cells.append(Cell(f"{fnum(mu)} ± {fnum(sd)}", runs=rels, notes=list(notes),
                                              value=mu, extra={"std": sd, "n": len(vals)}))
                    t.add(lab + cells)
    return t


# ── Config table and cell-level config checks ─────────────────────────────────

def _cfg_keys(flat: dict) -> dict:
    """Config leaves minus ignored keys."""
    return {k: v for k, v in flat.items() if not any(re.search(p, k) for p in CONFIG_IGNORE)}


def check_cell_configs(ctx: Ctx, tables: list[Table]) -> dict:
    """Flag (‡) cells whose ≥2 runs disagree on a config value; returns details."""
    details: dict = {}
    for t in tables:
        allowed = CELL_CONFIG_MAY_DIFFER["*"] + CELL_CONFIG_MAY_DIFFER.get(t.key, [])
        for i, row in enumerate(t.rows):
            for j, c in enumerate(row):
                rels = sorted(set(c.runs))
                if len(rels) < 2:
                    continue
                cfgs = [_cfg_keys(ri.flat_config(ctx.by_rel[r])) for r in rels if r in ctx.by_rel]
                if len(cfgs) < 2 or not any(cfgs):
                    continue
                keys = set().union(*cfgs)
                bad = sorted(k for k in keys
                             if len({json.dumps(cf.get(k), default=str, sort_keys=True) for cf in cfgs}) > 1
                             and not any(re.search(p, k) for p in allowed))
                if bad:
                    if "cfgdiff" not in c.notes:
                        c.notes.append("cfgdiff")
                    if "cfgdiff" not in t.note_order:
                        t.note_order.append("cfgdiff")
                    details[f"{t.key}|{i}|{j}"] = bad
    return details


def t12_config(ctx: Ctx, tables: list[Table]) -> Table:
    """Config values actually used, per table and dataset; flags disagreement."""
    sp = SPEC["t12_config"]
    t = Table("t12_config", sp["caption"], ["Config key", "Value(s) used", "Tables", "Disagreement"], 1)
    usage: dict[str, dict] = {}       # key -> {value_json: set(tables)}
    per_td: dict[tuple, dict] = {}    # (table, dataset) -> key -> set(values)
    for tb in tables:
        rels = {r for row in tb.rows for c in row for r in c.runs}
        for rel in rels:
            row = ctx.by_rel.get(rel)
            if row is None:
                continue
            flat = _cfg_keys(ri.flat_config(row))
            for k, v in flat.items():
                vj = json.dumps(v, default=str, sort_keys=True)
                usage.setdefault(k, {}).setdefault(vj, set()).add(tb.key)
                per_td.setdefault((tb.key, row.get("dataset")), {}).setdefault(k, set()).add(vj)
    if not usage:
        t.add([Cell("—", notes=["missing"]), Cell("—"), Cell("—"), Cell("—")])
        t.register("nocfg", "no run used by the tables has a saved `config` block.")
        return t
    allowed = CELL_CONFIG_MAY_DIFFER["*"]
    for k in sorted(usage):
        vals = usage[k]
        tabs = sorted(set().union(*vals.values()))
        dis = sorted(f"{tk} ({L(ds)})" for (tk, ds), kv in per_td.items()
                     if len(kv.get(k, ())) > 1
                     and not any(re.search(p, k) for p in allowed + CELL_CONFIG_MAY_DIFFER.get(tk, [])))
        vtxt = "; ".join(f"{v} [{','.join(sorted(ts))}]" if len(vals) > 1 else v for v, ts in sorted(vals.items()))
        t.add([k, Cell(vtxt), Cell(", ".join(tabs)), Cell("; ".join(dis) if dis else "")])
    return t


# ── Provenance and writing ────────────────────────────────────────────────────

def provenance(tables: list[Table], cfg_details: dict) -> dict:
    """{table: {"<row labels> | <column>": {text, runs, notes, value}}}."""
    out: dict = {}
    for t in tables:
        d: dict = {}
        for i, row in enumerate(t.rows):
            labs = " / ".join(c.text for c in row[:t.n_label])
            for j, c in enumerate(row[t.n_label:], start=t.n_label):
                d[f"{labs} | {t.header[j]} | r{i}"] = {
                    "text": c.text, "runs": sorted(set(c.runs)),
                    "notes": [t.note_text(n) for n in c.notes],
                    "value": _jsonable(c.value),
                    **({"config_disagreement": cfg_details[f"{t.key}|{i}|{j}"]}
                       if f"{t.key}|{i}|{j}" in cfg_details else {}),
                    **({k: v for k, v in c.extra.items()}),
                }
        out[t.key] = {"caption": t.caption, "cells": d}
    return out


def write_tables(tables: list[Table], out_dir: Path) -> None:
    """Write .tex and .md for each table."""
    for t in tables:
        (out_dir / f"{t.key}.tex").write_text(render_tex(t), encoding="utf-8")
        (out_dir / f"{t.key}.md").write_text(render_md(t), encoding="utf-8")


# ── E0 check ──────────────────────────────────────────────────────────────────

def check_e0(root: Path, tol: float, csv_root: Path, dataset: str = "all") -> int:
    """Compare E0_repro runs with committed legacy CSV rows. Returns exit code.

    dataset 'imagenette' / 'tiny' checks only that dataset's cell (multi-account split).
    """
    df = ri.build_index(root)
    ok = ri.eval_runs(df)
    e0 = ri.find(ok, exp_id=EXP["E0"])
    fails = 0
    checks = [c for c in E0_CHECKS if dataset == "all"
              or ("tiny" if c["dataset"].startswith("tiny") else c["dataset"]) == dataset]
    for chk in checks:
        path = csv_root / chk["csv"]
        if not path.is_file():
            print(f"FAIL  {chk['dataset']}: reference CSV not found: {path}")
            fails += 1
            continue
        with open(path, newline="", encoding="utf-8") as f:
            ref_rows = [r for r in csv.DictReader(f)
                        if all(r.get(k) == v for k, v in chk["csv_row"].items())
                        and r.get("dataset", chk["dataset"]) in (chk["dataset"], "", None)]
        if len(ref_rows) != 1:
            print(f"FAIL  {chk['dataset']}: expected exactly 1 CSV row matching {chk['csv_row']} "
                  f"in {path}, found {len(ref_rows)}")
            fails += 1
            continue
        ref = ref_rows[0]
        runs = ri.find(e0, where={"dataset": chk["dataset"], **chk["run"], "defense": ["none", None]})
        for m in chk["metrics"]:
            # clean_acc may come from any listed attack's run (same clean images);
            # robust metrics only from a run of the CSV row's attack.
            atts = chk["attacks"] if m == "clean_acc" else [chk["csv_row"]["attack"]]
            cand = ri.find(runs, attack=atts)
            row, rels = ri.pick_latest(cand)
            refv = float(ref[m])
            if row is None or ri.is_missing(row.get(m)):
                reason = ri.failure_reason(df, {"exp_id": EXP["E0"], "dataset": chk["dataset"], **chk["run"]})
                print(f"FAIL  {chk['dataset']} {chk['run']} {m}: no E0_repro run ({reason}); reference {refv}")
                fails += 1
                continue
            v = float(row[m])
            status = "PASS" if abs(v - refv) <= tol else "FAIL"
            fails += status == "FAIL"
            extra = f" ({len(rels)} runs matched; latest used)" if len(rels) > 1 else ""
            print(f"{status}  {chk['dataset']} {chk['run']} {m}: run={v:.6f} ref={refv:.6f} "
                  f"|Δ|={abs(v - refv):.6f} tol={tol} n={row.get('n_images')} [{row['run_rel']}]{extra}")
    print(f"[check-e0] {'ALL PASS' if fails == 0 else f'{fails} FAIL'}")
    return 0 if fails == 0 else 1


# ── Legacy parity check (--check-legacy) ─────────────────────────────────────

_RETIRED_APRIL = ("RETIRED (April 2026 code: attack-normalisation bug fixed in cb4adf7, 1,000 images, "
                  "PGD-10; see docs/AUDIT.md B1)")
_RETIRED_NO_CKPT = "RETIRED (no Imagenette defended checkpoint survives; see docs/AUDIT.md)"
# One entry per committed CSV. `exp`: exp_id of the revision runs compared with its
# rows (robust metric); `clean_exp`: exp_ids whose `clean` runs give the full-set clean.
LEGACY_CHECKS = [
    {"csv": "results/tiny-imagenet/phase1_results.csv", "dataset": "tiny-imagenet", "defense": "none",
     "exp": EXP["E2"], "clean_exp": [EXP["E1"], EXP["E2"]], "retired": {}},
    {"csv": "results/imagenette/phase1_results.csv", "dataset": "imagenette", "defense": "none",
     "exp": EXP["E2"], "clean_exp": [EXP["E1"], EXP["E2"]],
     "retired": {"fp32": _RETIRED_APRIL, "int4": _RETIRED_APRIL}},
    {"csv": "results/tiny-imagenet/phase2_at_results.csv", "dataset": "tiny-imagenet", "defense": "at",
     "exp": EXP["E2_legacy"], "clean_exp": [EXP["E2_legacy"]], "retired": {}},
    {"csv": "results/tiny-imagenet/phase2_atkd_results.csv", "dataset": "tiny-imagenet", "defense": "at_kd",
     "exp": EXP["E2_legacy"], "clean_exp": [EXP["E2_legacy"]], "retired": {}},
    {"csv": "results/imagenette/phase2_at_results.csv", "dataset": "imagenette", "defense": "at",
     "exp": EXP["E2_legacy"], "clean_exp": [], "retired": "all", "retired_text": _RETIRED_NO_CKPT},
    {"csv": "results/imagenette/phase2_atkd_results.csv", "dataset": "imagenette", "defense": "at_kd",
     "exp": EXP["E2_legacy"], "clean_exp": [], "retired": "all", "retired_text": _RETIRED_NO_CKPT},
]
LEGACY_STOCHASTIC = {"pgd", "patch"}   # July PGD random start / patch location were unseeded


def check_legacy(root: Path, tol: float, csv_root: Path) -> int:
    """Compare every committed legacy CSV row with the revision runs that re-measure it.

    Undefended rows (phase1) ← E2_main (robust) and E1_clean / E2_main (clean);
    July TinyImageNet defended rows (phase2_at / phase2_atkd) ← E2_legacy.
    A patch row whose clean_acc differs from the same model's FGSM-row clean_acc
    holds the 500-image patch-subset clean, so it is compared with the patch
    run's clean_acc; otherwise clean is compared with the full-set clean run.
    Reference values are READ from the CSVs at runtime. Statuses: PASS, FAIL,
    "FAIL (stochastic attack — unseeded in July)" for PGD/patch robust (still a
    FAIL), RETIRED (row not reproducible by design), MISSING (no run yet).

    Returns:
        0 if no FAIL and no MISSING, else 1.
    """
    df = ri.build_index(root)
    ok = ri.eval_runs(df)
    n_fail = n_miss = n_pass = n_ret = 0
    print(f"{'status':<44} {'csv':<46} {'prec':<5} {'attack':<7} {'metric':<10} "
          f"{'ref':>9} {'run':>9} {'|Δ|':>9}  n  run_dir")
    for chk in LEGACY_CHECKS:
        path = csv_root / chk["csv"]
        if not path.is_file():
            print(f"{'MISSING':<44} {chk['csv']:<46} reference CSV not found: {path}")
            n_miss += 1
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f)
                    if r.get("dataset", chk["dataset"]) in (chk["dataset"], "", None)
                    and r.get("defense", "none") in (chk["defense"], "")]
        fgsm_clean = {r["compression"]: r.get("clean_acc") for r in rows if r.get("attack") == "fgsm"}
        dfilt = ["none", None] if chk["defense"] == "none" else chk["defense"]
        for r in rows:
            prec, att = r.get("compression"), r.get("attack")
            retired = chk["retired_text"] if chk["retired"] == "all" else chk["retired"].get(prec)
            for metric in ("clean_acc", "robust_acc"):
                refv = float(r[metric])
                head = f"{chk['csv']:<46} {prec:<5} {att:<7} {metric:<10} {refv:>9.4f}"
                if retired:
                    print(f"{'RETIRED':<44} {head}  {retired}")
                    n_ret += 1
                    continue
                base = ri.find(ok, where={"dataset": chk["dataset"], "precision": prec, "defense": dfilt})
                subset_clean = (metric == "clean_acc" and att == "patch" and fgsm_clean.get(prec) is not None
                                and abs(float(fgsm_clean[prec]) - refv) > 1e-9)
                if metric == "robust_acc" or subset_clean:
                    cand = ri.find(base, exp_id=chk["exp"], attack=att)
                else:
                    cand = ri.find(base, exp_id=chk["clean_exp"], attack="clean")
                    if not len(cand):   # any full-set attack run carries the same full-set clean
                        cand = ri.find(base, exp_id=chk["clean_exp"] + [chk["exp"]], attack=["fgsm", "pgd"])
                row, rels = ri.pick_latest(cand)
                if row is None or ri.is_missing(row.get(metric)):
                    print(f"{'MISSING':<44} {head} {'—':>9} {'—':>9}  "
                          f"({ri.failure_reason(df, {'exp_id': chk['exp'], 'dataset': chk['dataset'], 'precision': prec})})")
                    n_miss += 1
                    continue
                v = float(row[metric])
                d = abs(v - refv)
                if d <= tol:
                    status = "PASS"
                    n_pass += 1
                else:
                    status = ("FAIL (stochastic attack — unseeded in July)"
                              if metric == "robust_acc" and att in LEGACY_STOCHASTIC else "FAIL")
                    n_fail += 1
                extra = f" ({len(rels)} runs; latest)" if len(rels) > 1 else ""
                print(f"{status:<44} {head} {v:>9.4f} {d:>9.4f}  {_itxt(row.get('n_images'))} "
                      f"[{row['run_rel']}]{extra}")
    print(f"[check-legacy] tol={tol}: {n_pass} PASS, {n_fail} FAIL, {n_miss} MISSING, {n_ret} RETIRED")
    return 0 if n_fail == 0 and n_miss == 0 else 1


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Build paper tables from the results root.")
    ap.add_argument("--root", default=None, help="results root (default: RESULTS_DIR / Kaggle default)")
    ap.add_argument("--out", default=None, help="output dir (default: <root>/tables)")
    ap.add_argument("--check-e0", action="store_true", help="E0 reproduction check against the committed CSVs")
    ap.add_argument("--dataset", default="all", choices=("all", "imagenette", "tiny"),
                    help="with --check-e0: check only this dataset's E0 cell")
    ap.add_argument("--check-legacy", action="store_true",
                    help="parity check: every committed legacy CSV row vs E2_main / E1_clean / E2_legacy runs")
    ap.add_argument("--tol", type=float, default=E0_TOL_DEFAULT,
                    help="tolerance (absolute) for --check-e0 / --check-legacy")
    ap.add_argument("--legacy-csv-root", default=str(_ROOT),
                    help="directory holding results/<dataset>/phase*_results.csv (default: repo root)")
    args = ap.parse_args()

    root = ri.default_root(args.root)
    if args.check_e0 and args.check_legacy:
        ap.error("--check-e0 and --check-legacy are separate modes; run them one at a time")
    if args.check_e0:
        return check_e0(root, args.tol, Path(args.legacy_csv_root), args.dataset)
    if args.check_legacy:
        return check_legacy(root, args.tol, Path(args.legacy_csv_root))

    out_dir = Path(args.out) if args.out else root / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(root)
    print(f"[make_tables] root={root}  runs={len(ctx.df_all)} ok={len(ctx.ok)} eval={len(ctx.ev)} "
          f"stats={'yes' if ctx.stats_present else 'NO'}")

    tables: list[Table] = []
    figs: list[str] = []
    tables.append(t01_clean(ctx, "full"))
    tables.append(t01_clean(ctx, "r10"))
    tables.append(t02_main(ctx, "full"))
    tables.append(t02_main(ctx, "r10"))
    tables.append(comparisons_table(
        ctx, "t02c_main_tests", SPEC["t02c_main_tests"]["caption"],
        lambda c: c.get("family") == SPEC["t02c_main_tests"]["family"] and c.get("kind") == "defense",
        "Robust (a)", "Robust (b)"))
    tables.append(t03_efficiency(ctx))
    tables.append(t04a_cosine(ctx))
    tables.append(t04b_pgdloss(ctx))
    tables.append(t04c_transfer(ctx))
    tables.append(t04d_logits(ctx))
    t5, series = t05_sweep(ctx)
    tables.append(t5)
    figs += fig_eps_sweep(series, out_dir)
    tables.append(t06_patch_fixed(ctx))
    tables.append(t07_combined(ctx))
    t8, f8 = t08_co_ablation(ctx, out_dir)
    tables.append(t8)
    figs += f8
    for k in ("t09_robust_teacher", "t10_pgd_at"):
        sp = SPEC[k]
        tables.append(comparisons_table(ctx, k, sp["caption"],
                                        lambda c, v=sp["variant"]: c.get("comparison") == v,
                                        sp["a_label"], sp["b_label"]))
    tables.append(t11_seeds(ctx))

    cfg_details = check_cell_configs(ctx, tables)
    tables.append(t12_config(ctx, tables))
    write_tables(tables, out_dir)
    prov = provenance(tables, cfg_details)
    prov["_meta"] = {"root": str(root), "stats_json": str(root / EXP["E8"] / "stats.json")
                     if ctx.stats_present else None, "figures": figs, "spec": SPEC}
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=1, default=str)
    print(f"[make_tables] wrote {len(tables)} tables, {len(figs)} figure files → {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
