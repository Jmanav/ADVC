"""scripts/backup_results.py snapshot rules (CPU, no network)."""

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("backup_results", REPO / "scripts" / "backup_results.py")
br = importlib.util.module_from_spec(spec)
sys.modules["backup_results"] = br
spec.loader.exec_module(br)


def _tree(root: Path) -> None:
    files = {
        "R0_train/run_a/ckpt_last.pt": b"x" * 100,
        "R0_train/run_a/ckpt_epoch7.pt": b"x" * 100,
        "R0_train/run_a/epochs.jsonl": b'{"epoch": 1}\n',
        "R0_train/run_a/metrics.json": b"{}",
        "R0_train/run_a/.lock": b"",
        "R0_train/run_b/running.json": b"{}",
        "R0_train/run_b/ckpt_last.pt.tmp": b"partial",
        "_queue/heartbeat_0.json": b"{}",
        "_queue/done/job1": b"",
        "_snapshot.json": b'{"snapshot_unix": 1}',
    }
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def test_snapshot_skips_transient_and_duplicate_files(tmp_path):
    root, stage = tmp_path / "results", tmp_path / "stage" / "results"
    _tree(root)
    n, _ = br.snapshot(root, stage)
    got = sorted(str(p.relative_to(stage)).replace("\\", "/") for p in stage.rglob("*") if p.is_file())
    assert got == sorted([
        "R0_train/run_a/ckpt_last.pt", "R0_train/run_a/epochs.jsonl", "R0_train/run_a/metrics.json",
        "_queue/done/job1", "_snapshot.json",
    ])
    assert n == 4  # _snapshot.json is written fresh, not counted
    stamp = json.loads((stage / "_snapshot.json").read_text())
    assert stamp["snapshot_unix"] > 1  # the stale root stamp is not copied


def test_small_files_are_copies_not_links(tmp_path):
    root, stage = tmp_path / "results", tmp_path / "stage" / "results"
    _tree(root)
    br.snapshot(root, stage)
    with open(root / "R0_train/run_a/epochs.jsonl", "ab") as f:  # appended in place during a session
        f.write(b'{"epoch": 2}\n')
    assert (stage / "R0_train/run_a/epochs.jsonl").read_bytes() == b'{"epoch": 1}\n'


def test_snapshot_replaces_previous_stage(tmp_path):
    root, stage = tmp_path / "results", tmp_path / "stage" / "results"
    _tree(root)
    br.snapshot(root, stage)
    (root / "R0_train/run_a/metrics.json").unlink()
    br.snapshot(root, stage)
    assert not (stage / "R0_train/run_a/metrics.json").exists()
