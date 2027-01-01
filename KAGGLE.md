# Running the revision experiments on Kaggle (GPU T4 x2)

Everything runs from one notebook, `notebooks/revision_queue_kaggle.ipynb`, in **Save & Run All (Commit)** mode. Each GPU runs one independent `scripts/run_queue.py` process; the code never uses DataParallel/DDP with bitsandbytes. Every number in every table comes from a `metrics.json` / `preds.npz` / `epochs.jsonl` written by a script.

## 1. One-time setup

1. **Get the code into Kaggle.**
   - **Internet ON (recommended):** the notebook runs `git clone -b revision-w1 https://github.com/Jmanav/ADVC.git` itself. Push the branch first. The commit used is printed in cell 2 and saved in every `metrics.json` (`env_info.git`).
   - **Internet OFF:** upload the repo folder as a Kaggle dataset, then add a line at the top of cell 2: `!cp -r /kaggle/input/<repo-dataset>/ADVC /kaggle/working/ADVC`. The clone is then skipped. You still need internet once, for the pip pins and the timm weight download; without it, attach both as datasets.
2. **Notebook settings:**
   - Accelerator **GPU T4 x2**. Cell 2 asserts that 2 GPUs are present.
   - Internet **On**.
   - Persistence: Files only.
   - **Secrets** (Add-ons → Secrets), for the hourly backup: `KAGGLE_USERNAME` and `KAGGLE_KEY`, the two values in the `kaggle.json` API token from your Kaggle account settings. Leave `BACKUP_DATASET = 'auto'` in cell 1: it backs up to `<KAGGLE_USERNAME>/advc-revision-results`, a private dataset created on the first upload. Set `BACKUP_DATASET = ''` to run without backup.
3. **Inputs (Add Input):**

   | Input | Why |
   |---|---|
   | Imagenette, full-size `imagenette2` (e.g. `adityakane/imagenette2`) | June paper runs used `/kaggle/working/imagenette2`. `kaggle_setup.py` refuses the 320-px copy unless `ALLOW_320 = True` (cell 1), which changes the data relative to the paper. |
   | TinyImageNet-200 (e.g. `albert1994/tinyimagenet`) | `kaggle_setup.py` builds `/kaggle/working/tiny_if` via `scripts/prepare_tiny_imagenet.py --root <input> --out /kaggle/working/tiny_if`. |
   | `jainmanav20/advc-results` | Holds `deit_small_ft.pt` (the TinyImageNet fine-tuned base, required for every TinyImageNet run) and the 6 July TinyImageNet defended checkpoints (`*_epoch07*.pt`, used only by `E2_legacy`). Their path must contain `tiny-imagenet`. |
   | From session 2 on: **the previous session's output of this notebook**, or the backup dataset `BACKUP_DATASET`, or both | Add Input → Notebook Output → this notebook → the latest version, and/or Add Input → Your Datasets → `advc-revision-results`. If the previous session was killed, its notebook output may be missing: use the backup dataset. Cell 3 restores only the newest snapshot (by `_snapshot.json`). |

## 2. Order of sessions

| Step | `MODE` (cell 1) | What to check before continuing |
|---|---|---|
| 1 | `smoke` | `pytest` passes, or only CUDA/data skips with a reason are reported. Every smoke job is `done` in the summary (cell 7). Total target < 15 min. Paste cell 7's output back to Claude. |
| 2 | `calibrate` | Paste the estimate table (GPU-h per tier, per-GPU wall clock with 2 shards) back to Claude. |
| 3 | `tier1` | Cell 5 runs E0 first and prints `--check-e0`, which must **PASS**: Imagenette INT8 clean vs 0.897325 and TinyImageNet FP32 FGSM vs 0.0554, ±0.005. If E0 fails, stop and report; do not run anything else. Repeat `tier1` sessions until the summary shows no `not-started` / `deferred` / `deadline` jobs. |
| 4 | `tier2` | T4 seeds 43/44 |
| 5 | `tier3` | E7 combined, T3 at ε = 4/255, TinyImageNet T2/T3 |

Smoke results go to the scratch dir `/kaggle/working/results_smoke` and are excluded from every table. Do **not** attach a smoke output as the results input of a tier session.

## 3. What one tier session does

- **Cell 3** (`kaggle_setup.py`):
  - checks GPUs and library pins;
  - extracts/links Imagenette and prepares TinyImageNet;
  - places `deit_small_ft.pt` where `models/loader.py` expects it;
  - links the July checkpoints under `/kaggle/working/legacy_ckpts/tiny-imagenet/{at,atkd}/`;
  - restores the newest attached results snapshot (notebook output or backup dataset, by `_snapshot.json`) into `/kaggle/working/results`.
- **Cell 3b** checks the Kaggle API credentials (stops the session at once if they are rejected) and starts `scripts/backup_results.py` in the background. Every `BACKUP_EVERY_MIN` minutes (default 60) it uploads a snapshot of `results/` as a new version of the private dataset. Hourly uploads keep the older versions; the session's final upload (cell 7) deletes all of them, so an account that attached an older version must re-select the latest before its next commit. Until then the dataset holds one version per hour of the session: check it fits the account's dataset storage quota (Kaggle profile → Datasets), since a failed upload is only logged. `ckpt_epoch*.pt` (a copy of `ckpt_last.pt`), locks, heartbeats and temporary files are left out. Upload errors are logged in `nb_logs/backup.log` and never stop the experiments.
- **Cell 5** starts two shards in parallel:
  ```
  python scripts/run_queue.py --queue queues/tier1.txt --gpu 0 --shard 0/2 --time-budget-h <B>
  python scripts/run_queue.py --queue queues/tier1.txt --gpu 1 --shard 1/2 --time-budget-h <B>
  ```
  - B = `SESSION_BUDGET_H` minus setup time minus `POST_RESERVE_H` (0.35 h for cells 6–7, plus 0.25 h for the final upload when the backup is on).
  - Job *i* belongs to shard *i* mod 2.
  - A job whose `#@ needs=` files do not exist yet (e.g. an eval waiting for a training run's `metrics.json`) is deferred and retried.
  - No job starts with < 20 min of budget left; no training with < 45 min, no TinyImageNet training with < 75 min, no long TinyImageNet evaluation (pgd / transfer / combined / patch) with < 40 min. Those are reported as `not-started` and run next session.
  - In `tier1` sessions, cell 5 first runs only the E0 jobs, then `make_tables.py --check-e0 --dataset DATASET`; if that fails, no other job runs.
  - Training stops cleanly between epochs when the next epoch would overrun (exit 4, resumable).
- **Cell 6**: in tier1 sessions with TinyImageNet, the legacy-parity check (`--check-legacy`). With `MODE = 'tables'`: the E0 and legacy checks, `stats.py` (E8) and `make_tables.py`. Tables go to `/kaggle/working/results/tables/`, with `provenance.json` mapping each cell to its run directories.
- **Cell 7** prints the per-shard summaries and any `failed.json`. It then deletes the data copies from `/kaggle/working` so the output stays small; results and logs are kept. With the backup on, it then makes the final upload and waits for it.

## 4. Persisting and resuming

- `/kaggle/working` is wiped between sessions. Two copies of `results/` persist: the committed notebook's output (only if the session ends normally) and the backup dataset (at most `BACKUP_EVERY_MIN` minutes old, even if the session is killed).
- A session that hits the 12 h limit or runs out of GPU quota is killed, and its notebook output is probably lost. Keep `SESSION_BUDGET_H` at or below (quota left ÷ quota rate) − 1 and at most 11, so the session ends on its own.
- Attach the notebook output, the backup dataset, or both to the next session (§1.3). Cell 3 restores the newest snapshot.
- **Resume rules:**

  | Situation | What happens |
  |---|---|
  | An evaluation with `metrics.json` | Skipped before any model is loaded |
  | A training run with `ckpt_last.pt` and no `metrics.json` | Resumes at the next epoch: trainable params, optimizer, scheduler, RNG and data-order state are restored |
  | A run that left `failed.json` | Retried on the next pass. The old `failed.json` is archived when it succeeds. |

- Re-running the same tier is always safe.
- Output size: each training run keeps `ckpt_last.pt` plus its final epoch file, ≈ 2 × (7.5 M trainable params + AdamW state) ≈ 180 MB. About 30 training runs across all tiers is roughly 5–6 GB, well under the 20 GB output limit.

## 5. Re-generating queues and tables

- `bash queues/make_queues.sh` regenerates `queues/*.txt` and `queues/targets_*.yaml`. Edit the script, never the `.txt` files.
- `python scripts/make_tables.py --root /kaggle/working/results` rebuilds every table. A missing or failed run is rendered as `—` with a footnote; no gap is ever filled.
- `python scripts/calibrate_time.py --estimate queues/tier1.txt` re-estimates the remaining work from `_calibration/calibration.json`.

## 6. Several accounts in parallel

Each account runs the same notebook on its own GPU quota, with a different `MODE` / `DATASET` (cell 1). Every queue line names its dataset, so `run_queue.py --dataset` splits the work without overlap. Each account backs up to its own `<username>/advc-revision-results` (`BACKUP_DATASET = 'auto'`).

**Once per account:**
- Import the notebook. Settings: GPU T4 x2, Internet On. Secrets: that account's own `KAGGLE_USERNAME` and `KAGGLE_KEY`.
- Share `jainmanav20/advc-results` with the other accounts (dataset → Settings → Sharing). TinyImageNet runs need its `deit_small_ft.pt`.
- After an account's first backup upload exists, share its `advc-revision-results` with the other two accounts the same way.

**Round 1: start all three at once.**

| Account | `MODE` | `DATASET` | Inputs besides the notebook | What it does |
|---|---|---|---|---|
| A | `tier1` | `tiny` | TinyImageNet, `advc-results` | TinyImageNet E0, R0 training (6 models), E1/E2/E4–E6 evals. About 12 h of 2-GPU time: one full session, the rest in round 2. |
| B | `tier1+tier2` | `imagenette` | Imagenette | Imagenette E0, R0 training (6 models), all Imagenette tier1 evals, then the T4 seeds (tier2). About 9 h. |
| C | `tier3` | `all` | Imagenette, TinyImageNet, `advc-results` | The tier3 trainings that need no tier1 model (T3 PGD-AT) and their evals. Jobs that need A's or B's models are deferred, and the queue stops when nothing else can run. |

**Round 2: attach every account's `advc-revision-results` in every session.**

| Account | `MODE` | `DATASET` | What it does |
|---|---|---|---|
| A | `tier1` | `tiny` | Finishes TinyImageNet tier1 (resumes from the checkpoints). Needs only A's own backup, so it can start as soon as A's round 1 ends. |
| C | `tier3` | `all` | T2 robust teacher (needs A's TinyImageNet FP32 AT model) and E7 combined attack (needs A's and B's models). Start it once A's and B's round-1 backups exist (A's TinyImageNet R0 models are done about 6.5 h into A's round 1). |

**Final:** any account, `MODE = 'tables'`, Accelerator None (no GPU quota), all three `advc-revision-results` attached. Cell 3 merges them; cell 6 runs the E0 / legacy checks, `stats.py` and `make_tables.py` over everything.

**Before every commit:** in the notebook's Input panel, check that each attached `advc-revision-results` is at its **latest version** (Kaggle pins the version that was current when you attached it).

**Watch in the first 20 minutes of a session** (the notebook log, or `nb_logs/` in the output of a running session):
- `setup ready:` from cell 3. If cell 3 stops with `setup not ready`, an input is missing: attach it and commit again.
- `[check-e0] ALL PASS` from cell 5 (tier1 sessions). Cell 5 runs only the E0 jobs first; if `check_e0` fails, **no other job runs** that session. Paste the output to Claude.
- TinyImageNet (account A): the first training epoch's time in `results/R0_train/*/epochs.jsonl`, and the it/s in `_queue/logs/`. TinyImageNet throughput after the local copy has not been measured yet; if one epoch takes more than about 75 min, stop and report it.
- `backup alive: True` in cell 5's progress lines.

**End-of-session guards (`run_queue.py`):** no new TinyImageNet training job starts with less than 75 min of budget left (one epoch), no long TinyImageNet evaluation (pgd / transfer / combined / patch, no partial resume) with less than 40 min left, and no other training with less than 45 min left. Those jobs are reported as `not-started` and run next session.

**How the merge works (cell 3 + `kaggle_setup.py`):** the newest snapshot of each account is restored, oldest first. Each run directory `<exp_id>/<run_name>/` is taken whole from one copy: a finished run (`metrics.json`) is never replaced by an unfinished one, and between unfinished copies the one with more epochs wins. Cell 5 checks E0 only for the session's `DATASET` (`make_tables.py --check-e0 --dataset`).

## 7. Do not

- Do not edit `configs/base.yaml`; it holds the paper's settings. Revision-only settings live in `configs/revision.yaml`.
- Do not change hyperparameters to improve results.
- Do not run experiments on CPU. Cell 2 asserts 2 GPUs (only `MODE = 'tables'` runs without them).
- Do not mix smoke and real results directories.
