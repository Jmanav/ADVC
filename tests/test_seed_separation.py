"""
tests/test_seed_separation.py

Seed separation of the image sets (CPU only, fake datasets, no images):

  * eval subset (scripts/evaluate.py build_data, spec from the real
    build_parser + resolve_spec): depends only on data_seed; identical across
    attack_seed values, across the global torch RNG state, and across repeated
    calls; the 500-image patch/combined prefix is the first 500 of the full
    permutation; the full permutation equals the legacy rule
    randperm(len(val), Generator().manual_seed(data_seed))[:val_subset_size].
  * training held-out slice (defenses/train_v2.py build_train_data): depends
    only on data_seed (build_train_data takes no train_seed; the July training
    permutation is seeded with base.yaml `seed`, which RunSpec.hyper() reads
    from the config, never from train_seed), and is disjoint from the training
    indices.

Dataset lengths 3925 / 9469 / 10000 / 100000 (Imagenette val / train,
TinyImageNet val / train) are faked, so no data is needed.

    python -m pytest tests/test_seed_separation.py -q
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
pytest.importorskip("timm")          # models.loader imports timm at module level
pytest.importorskip("torchvision")   # utils.datasets
pytest.importorskip("tqdm")          # defenses.train_v2

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import utils.datasets as udatasets  # noqa: E402
from models.loader import load_config  # noqa: E402

LENGTHS = [3925, 9469, 10000, 100000]


def _load_script(name: str):
    """Import scripts/<name>.py by path (scripts/ is not a package)."""
    path = _ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_advc_test_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def evaluate():
    return _load_script("evaluate")


class _FakeFolder:
    """Just enough of an ImageFolder: len, targets, samples (paths never opened)."""

    def __init__(self, n: int) -> None:
        self.targets = [i % 10 for i in range(n)]
        self.samples = [(f"/fake/{i}.JPEG", t) for i, t in enumerate(self.targets)]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int):  # pragma: no cover - never loaded
        raise RuntimeError("fake dataset: no images")


def _cfg(n: int) -> dict:
    cfg = copy.deepcopy(load_config(str(_ROOT / "configs" / "base.yaml")))
    cfg["dataset"]["val_subset_size"] = n
    cfg["dataset"]["train_subset_size"] = n
    return cfg


def _rev() -> dict:
    return yaml.safe_load((_ROOT / "configs" / "revision.yaml").read_text(encoding="utf-8"))


# ── eval subset ───────────────────────────────────────────────────────────────

def _eval_indices(evaluate, monkeypatch, n: int, extra_args: list[str], global_seed: int = 0) -> tuple:
    monkeypatch.setattr(udatasets, "build_remapped_folder", lambda root, tf, cfg: _FakeFolder(n))
    cfg = _cfg(n)
    args = evaluate.build_parser().parse_args(
        ["--dataset", "imagenette", "--precision", "fp32", "--attack", "pgd", "--exp-id", "T"] + extra_args)
    spec = evaluate.resolve_spec(args, cfg, _rev())
    torch.manual_seed(global_seed)                  # must not matter
    _, idx, labels, info = evaluate.build_data(cfg, spec)
    return idx, labels, info, spec


@pytest.mark.parametrize("n", LENGTHS)
def test_eval_subset_independent_of_attack_seed(evaluate, monkeypatch, n: int) -> None:
    a, la, ia, sa = _eval_indices(evaluate, monkeypatch, n, ["--attack-seed", "0"], global_seed=0)
    b, lb, ib, sb = _eval_indices(evaluate, monkeypatch, n, ["--attack-seed", "1234"], global_seed=99)
    assert sa["attack_seed"] != sb["attack_seed"] and sa["data_seed"] == sb["data_seed"]
    assert a == b and la == lb
    assert ia["sha256_indices_labels"] == ib["sha256_indices_labels"]
    # Repeated call, same arguments: identical.
    c, _, _, _ = _eval_indices(evaluate, monkeypatch, n, ["--attack-seed", "0"], global_seed=5)
    assert c == a


@pytest.mark.parametrize("n", LENGTHS)
def test_eval_full_is_legacy_permutation_and_prefix(evaluate, monkeypatch, n: int) -> None:
    full, _, info, spec = _eval_indices(evaluate, monkeypatch, n, ["--subset", "full"])
    g = torch.Generator()
    g.manual_seed(int(spec["data_seed"]))
    assert full == torch.randperm(n, generator=g)[:n].tolist()
    assert len(full) == n and sorted(full) == list(range(n))
    assert info["kind"] == "full"
    p500, _, info500, _ = _eval_indices(evaluate, monkeypatch, n, ["--subset", "500"])
    assert p500 == full[:500]
    assert info500["kind"] == "prefix" and info500["n"] == 500


def test_eval_default_subsets_from_revision_yaml(evaluate, monkeypatch) -> None:
    """patch / combined default to the 500 prefix, pgd / fgsm to the full set."""
    n = 3925
    monkeypatch.setattr(udatasets, "build_remapped_folder", lambda root, tf, cfg: _FakeFolder(n))
    cfg, rev = _cfg(n), _rev()
    out = {}
    for attack in ("fgsm", "pgd", "patch", "combined"):
        args = evaluate.build_parser().parse_args(
            ["--dataset", "imagenette", "--precision", "fp32", "--attack", attack, "--exp-id", "T"])
        spec = evaluate.resolve_spec(args, cfg, rev)
        out[attack] = evaluate.build_data(cfg, spec)[1]
    assert out["fgsm"] == out["pgd"] and len(out["pgd"]) == n
    assert out["patch"] == out["combined"] == out["pgd"][:500]


def test_eval_subset_depends_on_data_seed(evaluate, monkeypatch) -> None:
    a, _, _, _ = _eval_indices(evaluate, monkeypatch, 3925, [])
    b, _, _, _ = _eval_indices(evaluate, monkeypatch, 3925, ["--data-seed", "7"])
    assert a != b and sorted(a) == sorted(b)


def test_eval_val_subset_size_truncates(evaluate, monkeypatch) -> None:
    monkeypatch.setattr(udatasets, "build_remapped_folder", lambda root, tf, cfg: _FakeFolder(5000))
    cfg = _cfg(3925)                                  # dataset larger than val_subset_size
    args = evaluate.build_parser().parse_args(
        ["--dataset", "imagenette", "--precision", "fp32", "--attack", "pgd", "--exp-id", "T"])
    spec = evaluate.resolve_spec(args, cfg, _rev())
    _, idx, _, info = evaluate.build_data(cfg, spec)
    g = torch.Generator()
    g.manual_seed(int(spec["data_seed"]))
    assert idx == torch.randperm(5000, generator=g)[:3925].tolist()
    assert info["n_permutation"] == 3925 and info["n_dataset"] == 5000


# ── training held-out slice ───────────────────────────────────────────────────

@pytest.fixture(scope="module")
def train_v2():
    import defenses.train_v2 as tv2
    return tv2


def _train_data(train_v2, monkeypatch, tmp_path: Path, n: int, data_seed: int,
                legacy_perm_seed: int = 42, holdout_n: int = 500, global_seed: int = 0):
    monkeypatch.setattr(train_v2, "build_remapped_folder", lambda root, tf, cfg: _FakeFolder(n))
    cfg = _cfg(n)
    cfg["dataset"]["train_dir"] = str(tmp_path)       # must exist; never read
    torch.manual_seed(global_seed)                     # must not matter
    return train_v2.build_train_data(cfg, legacy_perm_seed=legacy_perm_seed, holdout_n=holdout_n,
                                     data_seed=data_seed)


def test_build_train_data_has_no_train_seed_argument(train_v2) -> None:
    params = inspect.signature(train_v2.build_train_data).parameters
    assert "train_seed" not in params
    assert "data_seed" in params


@pytest.mark.parametrize("n", [9469, 100000])
def test_holdout_depends_only_on_data_seed(train_v2, monkeypatch, tmp_path, n: int) -> None:
    a = _train_data(train_v2, monkeypatch, tmp_path, n, data_seed=42, global_seed=0)
    b = _train_data(train_v2, monkeypatch, tmp_path, n, data_seed=42, global_seed=12345)
    assert a.holdout_indices_full == b.holdout_indices_full
    assert a.train_indices == b.train_indices
    assert a.holdout_sha256 == b.holdout_sha256
    g = torch.Generator()
    g.manual_seed(42)
    assert a.holdout_indices_full == torch.randperm(n, generator=g)[:500].tolist()
    c = _train_data(train_v2, monkeypatch, tmp_path, n, data_seed=43)
    assert c.holdout_indices_full != a.holdout_indices_full


@pytest.mark.parametrize("n", [9469, 100000])
def test_holdout_disjoint_from_training(train_v2, monkeypatch, tmp_path, n: int) -> None:
    d = _train_data(train_v2, monkeypatch, tmp_path, n, data_seed=42)
    hold, train = set(d.holdout_indices_full), set(d.train_indices)
    assert len(hold) == 500 == len(d.holdout_indices_full)
    assert not (hold & train)
    # train_subset_size == n: every image is either trained on or held out.
    assert hold | train == set(range(n))
    assert len(d.train_indices) == n - 500
    assert d.holdout_indices == d.holdout_indices_full
    assert d.n_train_folder == n


def test_training_order_seeded_by_config_seed_not_data_seed(train_v2, monkeypatch, tmp_path) -> None:
    """The July training permutation uses legacy_perm_seed (base.yaml seed);
    changing data_seed changes only which images are held out."""
    n = 9469
    a = _train_data(train_v2, monkeypatch, tmp_path, n, data_seed=42)
    c = _train_data(train_v2, monkeypatch, tmp_path, n, data_seed=43)
    g = torch.Generator()
    g.manual_seed(42)
    perm = torch.randperm(n, generator=g).tolist()
    for d in (a, c):
        hold = set(d.holdout_indices_full)
        assert d.train_indices == [i for i in perm if i not in hold]


def test_runspec_hyper_perm_seed_ignores_train_seed(train_v2) -> None:
    """RunSpec.hyper()['legacy_perm_seed'] is base.yaml `seed` for any train_seed."""
    cfg = load_config(str(_ROOT / "configs" / "base.yaml"))
    rev = _rev()
    r, _, _ = train_v2.resolve_recipe(rev, "paper", {})
    seeds = []
    for ts in (0, 42, 1000):
        spec = train_v2.RunSpec(
            dataset=cfg["dataset"]["name"], precision="fp32", defense="at", recipe_name="paper",
            recipe=r, overrides={}, recipe_notes=[], eps=float(cfg["defense"]["at_eps"]),
            teacher=None, train_seed=ts, data_seed=42, holdout_n=500, eval_every_epoch=True,
            smoke=False, num_workers=0, run_dir=Path("."), exp_id="T", run_name="t",
            keep_all_epochs=False, force_restart=False, cfg=cfg, rev=rev,
            base_yaml_sha256="", revision_yaml_sha256="")
        seeds.append(spec.hyper()["legacy_perm_seed"])
    assert seeds == [int(cfg["seed"])] * 3
