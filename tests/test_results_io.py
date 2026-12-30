"""
tests/test_results_io.py

CPU-only tests of the revision bookkeeping layer (tmp_path, no GPU, no data):

  * utils/results_io.py: atomic metrics.json / preds.npz writes, is_done,
    failed.json handling, RunLock semantics (busy / stale / release);
  * scripts/run_queue.py: parse_queue (comments, `#@ needs=` / `#@ id=`
    annotations), parse_shard, resolve_need, and sharding through
    `main(--dry-run)` (no subprocess is started);
  * scripts/make_tables.py: a fake results tree written with results_io renders
    "—" for every cell without a run and the real value where a run exists;
  * scripts/stats.py: exact McNemar p-value and Holm adjustment on hand examples.

    python -m pytest tests/test_results_io.py -q
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils import results_io as rio  # noqa: E402


def _load_script(name: str):
    """Import scripts/<name>.py by path (scripts/ is not a package)."""
    path = _ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_advc_test_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ══ results_io ════════════════════════════════════════════════════════════════

def test_run_dir_validation(tmp_path: Path) -> None:
    rd = rio.run_dir(tmp_path, "E2_main", "imagenette_fp32_none_fgsm", create=True)
    assert rd.is_dir() and rd == tmp_path / "E2_main" / "imagenette_fp32_none_fgsm"
    for bad in ("", "a/b", "a\\b", ".", ".."):
        with pytest.raises(ValueError):
            rio.run_dir(tmp_path, "E2", bad)
        with pytest.raises(ValueError):
            rio.run_dir(tmp_path, bad, "x")


def test_preds_then_metrics_marks_done(tmp_path: Path) -> None:
    rd = rio.run_dir(tmp_path, "E2_main", "r", create=True)
    assert not rio.is_done(rd)
    assert rio.read_metrics(rd) is None
    idx = np.arange(5, dtype=np.int64)
    p = rio.write_preds(rd, indices=idx, labels=np.array([1, 2, 3, 4, 5]),
                        clean_pred=[1, 2, 0, 4, 5], skipped=None)
    assert p.name == "preds.npz"
    assert not rio.is_done(rd)                       # preds alone is not "done"
    with np.load(p, allow_pickle=False) as z:
        assert sorted(z.files) == ["clean_pred", "indices", "labels"]   # None values dropped
        assert np.array_equal(z["indices"], idx)
        assert z["clean_pred"].tolist() == [1, 2, 0, 4, 5]
    (rd / rio.RUNNING_FILE).write_text("{}")
    rio.write_metrics(rd, {"clean_acc": 0.8, "nan_value": float("nan"), "path": Path("a/b")})
    assert rio.is_done(rd)
    m = rio.read_metrics(rd)
    assert m == {"clean_acc": 0.8, "nan_value": None, "path": "a/b"}   # strict JSON, NaN -> null
    assert not (rd / rio.RUNNING_FILE).exists()      # cleared on completion
    # Atomic writes leave no temp files behind.
    assert sorted(f.name for f in rd.iterdir()) == ["metrics.json", "preds.npz"]


def test_preds_overwrite_is_atomic_replace(tmp_path: Path) -> None:
    rd = rio.run_dir(tmp_path, "E", "r", create=True)
    rio.write_preds(rd, a=[1, 2])
    rio.write_preds(rd, a=[3, 4, 5])
    with np.load(rd / "preds.npz") as z:
        assert z["a"].tolist() == [3, 4, 5]
    assert sorted(f.name for f in rd.iterdir()) == ["preds.npz"]


def test_failed_is_not_done_and_is_archived_on_success(tmp_path: Path) -> None:
    rd = rio.run_dir(tmp_path, "E", "r", create=True)
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        rio.write_failed(rd, exc, extra={"run_name": "r"})
    assert not rio.is_done(rd)
    f = json.loads((rd / rio.FAILED_FILE).read_text())
    assert f["status"] == "failed" and f["error_type"] == "RuntimeError" and f["error"] == "boom"
    assert "boom" in (rd / rio.FAILED_TB_FILE).read_text()
    rio.write_metrics(rd, {"ok": True})
    assert rio.is_done(rd)
    assert not (rd / rio.FAILED_FILE).exists()
    names = sorted(f.name for f in rd.iterdir())
    assert any(n.startswith("failed_") and n.endswith(".json") for n in names), names
    assert any(n.startswith("failed_traceback_") and n.endswith(".txt") for n in names), names


def test_lock_acquire_busy_release(tmp_path: Path) -> None:
    rd = rio.run_dir(tmp_path, "E", "r", create=True)
    lk = rio.RunLock(rd, info={"what": "test"}).acquire()
    assert lk.held and (rd / rio.LOCK_FILE).is_file() and (rd / rio.RUNNING_FILE).is_file()
    info = rio.read_lock(rd / rio.LOCK_FILE)
    assert info["pid"] == os.getpid() and info["hostname"] == socket.gethostname()
    assert info["what"] == "test"
    assert rio.lock_is_live(rd / rio.LOCK_FILE)
    with pytest.raises(rio.LockBusy):                 # same host, live pid, fresh
        rio.RunLock(rd).acquire()
    assert list(rio.iter_live_locks(tmp_path)) == [rd / rio.LOCK_FILE]
    lk.release()
    assert not (rd / rio.LOCK_FILE).exists() and not (rd / rio.RUNNING_FILE).exists()
    assert not rio.lock_is_live(rd / rio.LOCK_FILE)
    with rio.RunLock(rd) as lk2:                      # re-acquirable; context manager releases
        assert lk2.held
    assert not (rd / rio.LOCK_FILE).exists()


def _write_lock(rd: Path, payload: dict, age_s: float = 0.0) -> Path:
    rd.mkdir(parents=True, exist_ok=True)
    p = rd / rio.LOCK_FILE
    p.write_text(json.dumps(payload))
    if age_s:
        t = time.time() - age_s
        os.utime(p, (t, t))
    return p


def test_stale_locks_are_broken(tmp_path: Path, capsys) -> None:
    # Same host, dead pid (pid 0 is never a live process for this check).
    rd1 = tmp_path / "E" / "dead_pid"
    _write_lock(rd1, {"pid": 0, "hostname": socket.gethostname()})
    assert not rio.lock_is_live(rd1 / rio.LOCK_FILE)
    with rio.RunLock(rd1) as lk:
        assert lk.held
    # Foreign host, heartbeat older than 30 min.
    rd2 = tmp_path / "E" / "old_foreign"
    _write_lock(rd2, {"pid": 1, "hostname": "some-other-kaggle-host"}, age_s=3600)
    assert not rio.lock_is_live(rd2 / rio.LOCK_FILE)
    with rio.RunLock(rd2) as lk:
        assert lk.held
    assert "breaking stale lock" in capsys.readouterr().out


def test_fresh_foreign_lock_is_live(tmp_path: Path) -> None:
    rd = tmp_path / "E" / "fresh_foreign"
    _write_lock(rd, {"pid": 1, "hostname": "some-other-kaggle-host"})
    assert rio.lock_is_live(rd / rio.LOCK_FILE)
    with pytest.raises(rio.LockBusy):
        rio.RunLock(rd).acquire()
    # Same host but heartbeat older than the 2 h same-host limit: stale.
    rd2 = tmp_path / "E" / "old_same_host"
    _write_lock(rd2, {"pid": os.getpid(), "hostname": socket.gethostname()}, age_s=3 * 3600)
    assert not rio.lock_is_live(rd2 / rio.LOCK_FILE)


def test_iter_live_locks_skips_underscore_dirs(tmp_path: Path) -> None:
    _write_lock(tmp_path / "_queue" / "x", {"pid": 1, "hostname": "h"})
    live = tmp_path / "E" / "run"
    _write_lock(live, {"pid": 1, "hostname": "h"})
    assert list(rio.iter_live_locks(tmp_path)) == [live / rio.LOCK_FILE]


# ══ run_queue ═════════════════════════════════════════════════════════════════

QUEUE = """\
# tier-1 queue (comment)
python scripts/evaluate.py --dataset tiny --attack pgd --exp-id E2   #@ needs=T1/a/ckpt_last.pt,E0/x/metrics.json  #@ id=e2_pgd

python scripts/evaluate.py --dataset imagenette --attack fgsm --exp-id E2
    # indented comment
python scripts/train_defense.py --dataset tiny --precision int8 --defense at --exp-id R0 #@ id=train_int8
python3 scripts/evaluate.py --attack clean #@needs=$RESULTS_DIR/z.txt
"""


@pytest.fixture(scope="module")
def run_queue():
    return _load_script("run_queue")


def _queue_file(tmp_path: Path) -> Path:
    q = tmp_path / "q.txt"
    q.write_text(QUEUE, encoding="utf-8")
    return q


def test_parse_queue(run_queue, tmp_path: Path) -> None:
    jobs = run_queue.parse_queue(_queue_file(tmp_path))
    assert [j["index"] for j in jobs] == [0, 1, 2, 3]
    assert [j["line_no"] for j in jobs] == [2, 4, 6, 7]
    assert [j["id"] for j in jobs] == ["e2_pgd", "job001", "train_int8", "job003"]
    assert jobs[0]["cmd"] == "python scripts/evaluate.py --dataset tiny --attack pgd --exp-id E2"
    assert jobs[0]["needs"] == ["T1/a/ckpt_last.pt", "E0/x/metrics.json"]
    assert jobs[1]["needs"] == [] and "#" not in jobs[1]["cmd"]
    assert jobs[2]["cmd"].endswith("--exp-id R0") and jobs[2]["needs"] == []
    assert jobs[3]["needs"] == ["$RESULTS_DIR/z.txt"]
    assert jobs[3]["cmd"] == "python3 scripts/evaluate.py --attack clean"


def test_parse_shard(run_queue) -> None:
    assert run_queue.parse_shard("0/2") == (0, 2)
    assert run_queue.parse_shard(" 1 / 3 ") == (1, 3)
    assert run_queue.parse_shard("0/1") == (0, 1)
    for bad in ("2/2", "0/0", "a", "1", "-1/2", ""):
        with pytest.raises(SystemExit):
            run_queue.parse_shard(bad)


def test_resolve_need_and_build_argv(run_queue, tmp_path: Path) -> None:
    root = tmp_path / "res"
    env = {"RESULTS_DIR": str(root), "ADVC_TEST_VAR": str(tmp_path / "abs")}
    assert run_queue.resolve_need("T1/a/ckpt_last.pt", root, env) == root / "T1/a/ckpt_last.pt"
    assert run_queue.resolve_need("$ADVC_TEST_VAR/x.pt", root, env) == tmp_path / "abs" / "x.pt"
    assert run_queue.resolve_need("$RESULTS_DIR/z.txt", root, env) == root / "z.txt"
    assert "ADVC_TEST_VAR" not in os.environ          # the env is restored afterwards
    argv = run_queue.build_argv("python scripts/evaluate.py --out $RESULTS_DIR --tag 'a b'", env)
    assert argv[0] == sys.executable
    assert argv[1:] == ["scripts/evaluate.py", "--out", str(root), "--tag", "a b"]


@pytest.mark.parametrize("shard,expected", [("0/2", [0, 2]), ("1/2", [1, 3]),
                                            ("0/3", [0, 3]), ("2/3", [2]), ("0/1", [0, 1, 2, 3])])
def test_sharding_dry_run(run_queue, tmp_path: Path, capsys, shard: str, expected: list) -> None:
    q = _queue_file(tmp_path)
    root = tmp_path / "res"
    (root / "T1" / "a").mkdir(parents=True)
    (root / "T1" / "a" / "ckpt_last.pt").write_bytes(b"x")     # 1 of job 0's 2 needs
    rc = run_queue.main(["--queue", str(q), "--shard", shard, "--out", str(root), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    shown = [i for i in range(4) if f"[{i:3d}]" in out]
    assert shown == expected, out
    if 0 in expected:
        assert "deps MISSING" in out and "+T1/a/ckpt_last.pt" in out and "-E0/x/metrics.json" in out
    assert not (root / "_queue").exists()              # dry run writes nothing


# ══ make_tables ═══════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def make_tables():
    pytest.importorskip("pandas")
    pytest.importorskip("yaml")
    return _load_script("make_tables")


def _write_eval_run(root: Path, exp: str, name: str, args: dict, top: dict,
                    labels, clean, adv) -> Path:
    """An eval run dir shaped like scripts/evaluate.py writes it (metrics from
    utils.metrics_v2, preds.npz with indices/labels/clean_pred/adv_pred)."""
    from utils.metrics_v2 import compute_metrics

    m = compute_metrics(labels, clean, adv)
    rd = rio.run_dir(root, exp, name, create=True)
    rio.write_preds(rd, indices=np.arange(len(labels), dtype=np.int64), labels=np.asarray(labels),
                    clean_pred=np.asarray(clean), adv_pred=np.asarray(adv))
    rec = {"schema": "advc_eval_v1", "exp_id": exp, "run_name": name, "status": "done",
           "args": {"smoke": False, **args}, **top, "n_images": m["n"],
           **{k: m[k] for k in ("clean_acc", "robust_acc", "asr_all", "asr_on_correct",
                                "n_initially_correct", "gap")}, "metrics": m}
    rio.write_metrics(rd, rec)
    return rd


LABELS10 = list(range(10))
CLEAN10 = [0, 1, 2, 3, 4, 5, 6, 0, 0, 0]
ADV10 = [0, 1, 2, 9, 9, 9, 9, 7, 1, 1]


def _row(t, *labels: str):
    for r in t.rows:
        if [c.text for c in r[: len(labels)]] == list(labels):
            return r
    raise AssertionError(f"row {labels} not in table {t.key}")


def test_make_tables_missing_cells_render_dash(make_tables, tmp_path: Path) -> None:
    root = tmp_path / "results"
    _write_eval_run(root, "E2_main", "imagenette_fp32_none_fgsm",
                    {"dataset": "imagenette", "precision": "fp32", "defense": "none", "attack": "fgsm"},
                    {"dataset": "imagenette", "precision": "fp32", "defense": "none", "attack": "fgsm"},
                    LABELS10, CLEAN10, ADV10)
    # A smoke run must never be used.
    _write_eval_run(root, "E2_main", "imagenette_fp32_none_pgd_smoke",
                    {"dataset": "imagenette", "precision": "fp32", "defense": "none", "attack": "pgd",
                     "smoke": True},
                    {"dataset": "imagenette", "precision": "fp32", "defense": "none", "attack": "pgd"},
                    LABELS10, CLEAN10, CLEAN10)
    ctx = make_tables.Ctx(root)
    t = make_tables.t02_main(ctx)
    # 2 datasets x 3 precisions x 3 defenses x 3 attacks.
    assert len(t.rows) == 2 * 3 * 3 * 3

    hit = _row(t, "Imagenette", "FP32", "None", "FGSM")
    texts = [c.text for c in hit[4:]]
    assert texts[0] == "10"                     # n
    assert texts[1] == "0.700"                  # clean
    assert texts[2] == "0.400"                  # robust (no E8 stats -> no CI)
    assert texts[3] == "0.600"                  # asr_all
    assert texts[4] == "0.571"                  # asr_on_correct = 4/7
    assert texts[5] == "0.300"                  # gap

    smoke = _row(t, "Imagenette", "FP32", "None", "PGD")
    assert all(c.text == "—" for c in smoke[4:]), [c.text for c in smoke[4:]]
    empty = _row(t, "TinyImageNet", "INT4", "AT+KD", "Patch")
    assert all(c.text == "—" for c in empty[4:])
    assert "missing" in empty[4].notes
    n_dash_rows = sum(all(c.text == "—" for c in r[4:]) for r in t.rows)
    assert n_dash_rows == len(t.rows) - 1

    md = make_tables.render_md(t)
    assert "—" in md and "0.700" in md
    tex = make_tables.render_tex(t)
    assert "0.700" in tex


def test_make_tables_accepts_evaluate_cli_vocabulary(make_tables, tmp_path: Path) -> None:
    """A run written the way scripts/evaluate.py writes it for the DOCUMENTED
    CLI values (`--dataset tiny`, `--defense atkd`, as in the evaluate.py /
    train_defense.py usage text; metrics.json stores `args` = vars(args) verbatim
    and the canonical dataset at top level) must land in the TinyImageNet /
    AT+KD cell of the main table. Fails if results_index prefers the raw CLI
    alias (`args.dataset` = "tiny", `args.defense` = "atkd") over the names
    make_tables / stats use ("tiny-imagenet", "at_kd")."""
    root = tmp_path / "results"
    _write_eval_run(root, "E2_main", "tiny_int8_atkd_pgd",
                    {"dataset": "tiny", "precision": "int8", "defense": "atkd", "attack": "pgd"},
                    {"dataset": "tiny-imagenet", "precision": "int8", "defense": "atkd", "attack": "pgd",
                     # evaluate.py records the slim checkpoint's meta; main tables require
                     # a recorded recipe == "paper" and a non-legacy format for defended rows.
                     "checkpoint": {"format": "advc_slim_v1",
                                    "meta": {"recipe_name": "paper", "train_seed": 42}}},
                    LABELS10, CLEAN10, ADV10)
    ctx = make_tables.Ctx(root)
    t = make_tables.t02_main(ctx)
    hit = _row(t, "TinyImageNet", "INT8", "AT+KD", "PGD")
    assert hit[5].text == "0.700", (
        "TinyImageNet/AT+KD run not picked up: index has dataset="
        f"{ctx.df_all['dataset'].tolist()} defense={ctx.df_all['defense'].tolist()}")


# ══ stats ═════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def stats():
    pytest.importorskip("pandas")
    pytest.importorskip("yaml")
    return _load_script("stats")


def test_mcnemar_exact_hand_example(stats) -> None:
    pytest.importorskip("scipy")
    # 10 discordant pairs: b = 1 (a right, b wrong), c = 9 (a wrong, b right),
    # plus 5 concordant-correct and 3 concordant-wrong images.
    a_ok = np.array([1] * 1 + [0] * 9 + [1] * 5 + [0] * 3, dtype=bool)
    b_ok = np.array([0] * 1 + [1] * 9 + [1] * 5 + [0] * 3, dtype=bool)
    r = stats.mcnemar_exact(a_ok, b_ok)
    assert r["b_a_right_b_wrong"] == 1 and r["c_a_wrong_b_right"] == 9
    # Two-sided exact binomial: 2 * P(X <= 1 | n=10, p=1/2) = 2 * 11/1024.
    assert r["p"] == pytest.approx(0.021484375, abs=1e-10)
    # No discordant pairs -> p = 1.
    assert stats.mcnemar_exact(a_ok, a_ok)["p"] == 1.0
    # Symmetric in the direction of the difference.
    assert stats.mcnemar_exact(b_ok, a_ok)["p"] == pytest.approx(r["p"], abs=1e-12)


def test_holm_hand_example(stats) -> None:
    # Sorted: 0.005 (x4 = 0.02), 0.01 (x3 = 0.03), 0.03 (x2 = 0.06), 0.04 (x1 = 0.04 -> max 0.06).
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-12)
    assert stats.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])   # capped at 1, monotone
    assert stats.holm([0.2]) == pytest.approx([0.2])
    assert stats.holm([]) == []
