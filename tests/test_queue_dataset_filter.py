"""run_queue.py --dataset split: every job belongs to exactly one dataset (CPU)."""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
spec = importlib.util.spec_from_file_location("run_queue", REPO / "scripts" / "run_queue.py")
rq = importlib.util.module_from_spec(spec)
sys.modules["run_queue"] = rq
spec.loader.exec_module(rq)


def test_job_dataset_parsing():
    assert rq.job_dataset("python scripts/evaluate.py --dataset tiny --precision fp32") == "tiny"
    assert rq.job_dataset("python scripts/evaluate.py --dataset=imagenette") == "imagenette"
    assert rq.job_dataset("python scripts/evaluate.py --dataset tiny-imagenet") == "tiny"
    assert rq.job_dataset("python scripts/stats.py") is None


def test_every_tier_job_has_one_dataset():
    for tier in ("tier1", "tier2", "tier3"):
        jobs = rq.parse_queue(REPO / "queues" / f"{tier}.txt")
        ds = [rq.job_dataset(j["cmd"]) for j in jobs]
        assert all(d in ("imagenette", "tiny") for d in ds), tier  # nothing is dropped by the split
