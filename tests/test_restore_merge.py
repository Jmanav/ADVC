"""scripts/kaggle_setup.py:restore() multi-source merge rules (CPU, no data)."""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("kaggle_setup", REPO / "scripts" / "kaggle_setup.py")
ks = importlib.util.module_from_spec(spec)
sys.modules["kaggle_setup"] = ks
spec.loader.exec_module(ks)


def _write(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


RUN = "R0_train/tiny_fp32_at_paper_s42"


def test_done_run_is_never_replaced_by_unfinished_copy(tmp_path):
    a = _write(tmp_path / "a", {f"{RUN}/ckpt_last.pt": "final", f"{RUN}/metrics.json": "{}",
                                f"{RUN}/epochs.jsonl": "1\n2\n3\n4\n5\n6\n7\n"})
    b = _write(tmp_path / "b", {f"{RUN}/ckpt_last.pt": "stale", f"{RUN}/epochs.jsonl": "1\n2\n"})
    root = tmp_path / "root"
    ks.restore([str(a), str(b)], root, [])  # b is the newer source
    assert (root / RUN / "ckpt_last.pt").read_text() == "final"
    assert (root / RUN / "metrics.json").is_file()


def test_done_copy_replaces_unfinished_run_whole(tmp_path):
    a = _write(tmp_path / "a", {f"{RUN}/ckpt_last.pt": "ep2", f"{RUN}/failed.json": "{}"})
    b = _write(tmp_path / "b", {f"{RUN}/ckpt_last.pt": "final", f"{RUN}/metrics.json": "{}"})
    root = tmp_path / "root"
    ks.restore([str(a), str(b)], root, [])
    assert (root / RUN / "ckpt_last.pt").read_text() == "final"
    assert not (root / RUN / "failed.json").exists()  # nothing of the older copy survives


def test_more_progress_wins_between_unfinished_copies(tmp_path):
    a = _write(tmp_path / "a", {f"{RUN}/ckpt_last.pt": "ep5", f"{RUN}/epochs.jsonl": "1\n2\n3\n4\n5\n"})
    b = _write(tmp_path / "b", {f"{RUN}/ckpt_last.pt": "ep2", f"{RUN}/epochs.jsonl": "1\n2\n"})
    root = tmp_path / "root"
    ks.restore([str(a), str(b)], root, [])
    assert (root / RUN / "ckpt_last.pt").read_text() == "ep5"


def test_disjoint_runs_are_unioned_and_locks_skipped(tmp_path):
    a = _write(tmp_path / "a", {"E2_main/imagenette_fp32_none_clean/metrics.json": "{}",
                                "_queue/summary_tier1_imagenette_0.json": "old"})
    b = _write(tmp_path / "b", {"E2_main/tiny_fp32_none_clean/metrics.json": "{}",
                                "E2_main/tiny_fp32_none_clean/.lock": "",
                                "_queue/summary_tier1_imagenette_0.json": "new"})
    root = tmp_path / "root"
    ks.restore([str(a), str(b)], root, [])
    assert (root / "E2_main/imagenette_fp32_none_clean/metrics.json").is_file()
    assert (root / "E2_main/tiny_fp32_none_clean/metrics.json").is_file()
    assert not (root / "E2_main/tiny_fp32_none_clean/.lock").exists()
    assert (root / "_queue/summary_tier1_imagenette_0.json").read_text() == "new"
