# Phase 0 audit: static, read-only (2026-12-30, branch `revision-w1`)

This audit was made by reading the code and its git history. Nothing was run: local Python was not available.

- **Bare `file:line` references** point at the current branch.
- **`<commit>:file:line` references** point at the code that produced the published CSVs. You can see that code with `git show <commit>:<file>`.
- **Provenance** is the commit dates checked against the CSV row timestamps.

Commits behind the published numbers:

| Results | Rows | Code |
|---|---|---|
| Imagenette Phase 1 | FP32 and INT4 | 2026-04-15T02:56–03:40Z, code between `79387ec` and `cb4adf7` |
| Imagenette Phase 1 | INT8 | `bac7982`, 2026-06-08 |
| Imagenette Phase 2 | FP32 and INT4 | `3f7be00`, 2026-06-07 |
| Imagenette Phase 2 | INT8 | `bac7982` |
| Imagenette Phase 3 | all | June |
| TinyImageNet Phase 1 | all | 2026-07-11, `f19b87d` |
| TinyImageNet Phase 2 | all | after `f599193` (2026-07-15), committed in `6b2b624` |

---

## 1. Code map

| Concern | Where |
|---|---|
| Datasets and transforms | `utils/datasets.py`: `build_remapped_folder` 206-218, `remap_subset_labels` 139-173, `build_eval_transform` 178-190, `build_train_transform` 193-201; synset table 34-45 |
| Legacy loaders (copied into each script) | `experiments/eval_phase1.py:93-157`, `eval_phase2_at.py:106-192`, `eval_phase2_atkd.py:113-189`, `eval_phase3.py:89-116` |
| Quantization | `models/loader.py`: INT8 `replace_linear_int8` 353-378 (`Linear8bitLt`, `has_fp16_weights=False`, threshold left at 0.0); INT4 `Linear4bit` NF4 with fp16 compute 475-491; head pad 263-265; fp32-bias guard 600-633; per-dataset paths 31-48 |
| Logits wrapper | `defenses/adversarial_training.py:36-50`, `experiments/eval_phase2_at.py:84-101`. It only unwraps `.logits`. There is no normalisation wrapper. |
| Defenses | `defenses/adversarial_training.py` (AT), `defenses/at_kd.py` (AT+KD), `defenses/common.py:108-132` (`fgsm_rs`) |
| Attacks | `attacks/fgsm.py:43-45` and `attacks/pgd.py:42-48` (torchattacks with `set_normalization_used` and `set_model_training_mode(False)`); `attacks/patch.py` (custom); `attacks/combined.py:57-59` |
| Legacy evaluation | `eval_phase1.py:213-256` (`run_clean_eval`, `run_adv_eval`). Logits are reduced to aggregates and per-image data is thrown away. |
| Metrics | `utils/metrics.py:20-85` |
| Published results | `results/<dataset>/phaseN_results.csv`. Phase 1 columns: `timestamp,dataset,model,compression,attack,clean_acc,robust_acc,asr,robustness_gap` (`eval_phase1.py:55-65`). Phase 2/3 add `defense` and `phase`. The Imagenette CSVs have no `dataset` column because older code wrote them. No CSV records n_images or PGD steps. |
| Revision harness | `run.py` plus `utils/{eval_core,runlog,seeding,tensor_cache,exp_config}.py`. Writes JSON to `results/<dataset>/runs/<run_id>.json`. Supports Wilson CIs, per-image 0/1 flags with indices and labels (`run.py:616-617`, `eval_core.py:222-229`), and resume keyed on subset_sha, seed, tf32, attack_sig and checkpoint path (`run.py:578-595`). Missing: patch and combined attacks (`eval_core.py:111` raises), predicted labels, ASR and gap. |

---

## 2. Answers to the open questions

**Imagenette prediction**
- The argmax runs over all **1000** logits (`utils/metrics.py:30`, `eval_core.py:147`).
- The remap applies to **labels** only: each folder index is mapped to its true ImageNet index (`datasets.py:165-172`).
- Training-time accuracy uses the same rule (`adversarial_training.py:175`, `at_kd.py:188`).

**Imagenette head: frozen or trained during defense?**
- It is **trained**. `_freeze_backbone` unfreezes the floating-point parameters of the last 4 blocks and of every name that contains "head" (`adversarial_training.py:269-284`; same at `bac7982:adversarial_training.py:269`). `at_kd.py:283` hardcodes `[-4:]`.
- At INT8/INT4 the head weight is quantized, so only its bias is trainable.

**Trainable parameter count**
- FP32: 4 × 1,774,464 + 385,000 = **7,482,856**. TinyImageNet: 7,174,856.
- INT8/INT4: integer weights fail the dtype filter (`:277`). Only the LayerNorm affine terms and Linear biases in the last 4 blocks (19,968) plus the head bias stay trainable. That is **20,968** for Imagenette and **20,168** for TinyImageNet; the current padded INT8 head gives 20,976 / 20,176.
- The July `3f7be00` "fp16 sim" INT8 rows trained all 7.48M. Those rows were deleted in `94203d2` and replaced in `bac7982`.

**TinyImageNet resolution and the patch**
- 64 px images go straight to 224 with `T.Resize(224)` (PIL bilinear, `datasets.py:186`, `base.yaml:65`). The following `CenterCrop(224)` does nothing.
- Every attack runs at 224. The 32×32 patch covers roughly 9×9 native pixels.

**TinyImageNet AT data, batch size, LR**

| Setting | Value | Source |
|---|---|---|
| Training images | Full 100k | `base.yaml:67`, `eval_phase2_at.py:182` |
| Imagenette training images | Full 9,469 | |
| Batch size | 16, both datasets | |
| Optimizer | AdamW, weight decay 0.01 | |
| LR | 1e-5 / 5e-6 / 1e-6 for fp32 / int8 / int4 | |
| Warmup | Epoch 1 at lr/10 | |
| Epochs | 7 | `base.yaml:113-119` |

The TinyImageNet backbone fine-tune (`scripts/finetune_backbone.py:151-177`, `base.yaml:99-103`):
- Full fine-tune, AdamW, lr 1e-4, weight decay 0.05, batch 64, 5 epochs, cosine schedule.
- Uses the full set unless `--n` is passed. Which `--n` was used for the paper checkpoint is not determinable.
- It is loaded *before* quantization (`loader.py:255-264, 328-335`), with `strict=False` (`:153`).

**Defended checkpoints (12 = 2 defenses × 3 precisions × 2 datasets)**
- **TinyImageNet: all 6 exist** locally in `results_advc/checkpoints/tiny-imagenet/{at,atkd}/` (epochs 01–07), together with `base/deit_small_ft.pt`. Byte-identical copies of the AT fp32 checkpoint and the base are in `results_advc_OLD_fp32only_backup/`.
- **Imagenette: none exist.** The `_output_*.zip` archives were not opened.
- No per-image predictions were ever saved.

**KD loss**
- The loss is `0.5·CE + 0.5·τ²·KLDivLoss(log_softmax(z_S/τ), softmax(z_T/τ))` with τ = 4 and `batchmean` (`at_kd.py:420, 557-561`; July `bac7982:at_kd.py:503`). The τ² factor is present.
- `KLDivLoss(input=log p_S, target=p_T)` computes **KL(p_T ‖ p_S)**.
- The KD term uses the **same batch as CE**: mixed clean/adversarial for TinyImageNet, and 100% adversarial for Imagenette in June. The adversarial examples are crafted against the **student**, and the teacher sees that same batch (`at_kd.py:539`).
- The teacher is `load_model(...,"fp32")` (`eval_phase2_atkd.py:451-454`), frozen with `eval()`, `requires_grad_(False)` and `no_grad` (`at_kd.py:381-383, 540`). For Imagenette it is the pretrained 1000-way model; for TinyImageNet it is the fine-tuned 200-way base.

**FGSM-RS step size actually used**

| Run | Random start | Step | Projection | Mixing |
|---|---|---|---|---|
| Imagenette (June) | none | ε | n/a | none (100% adversarial) (`bac7982:adversarial_training.py:437-440`, `at_kd.py:481`) |
| TinyImageNet (July, `f599193`) | U(−ε, ε) | ε | **none**, so it reaches 2ε | 50% (`f599193:defenses/adversarial_training.py:477-490`) |
| Current branch | U(−ε, ε) | 1.25ε = 10/255 | onto B∞(x, ε), then [0,1] | 50% (`defenses/common.py:108-132`, `base.yaml:135-136`) |

No published checkpoint uses the current recipe.

**Patch: universal or per image, and its location**
- One patch is shared per batch: a (C,32,32) tensor expanded over the batch (`patch.py:104,116`), optimised on the mean CE of that batch (`:124`).
- It is scored on the same images it was optimised on.
- Location: one `randint` (row, col) per batch call, fixed across steps (`patch.py:95-97`). It comes from the global RNG, which is not seeded during evaluation.
- Optimisation: initialised U[0,1] (`:104`), sign ascent with lr 0.05, 150 steps, clamped to [0,1], applied by overwrite `x*(1-mask)+patch*mask` (`:119,127-129,137`).
- There is no fixed-location option.
- The result depends on batch composition: batch 32 now, 64 in April.

**ASR**
- `mean(pred != label)` over **all** images, i.e. 1 − robust_acc (`metrics.py:48-63`).
- There is no variant restricted to initially correct images.
- Gap = clean − robust (`metrics.py:85`).

**Gradient flow through bitsandbytes**
- Weights are frozen, so no straight-through estimator is needed for them.
- INT8 (`threshold=0`) forward casts activations fp32→fp16 and int8-quantizes them per row inside `MatMul8bitLt`. The GEMM is int8 × int8 (R-001 trace).
- INT8 backward computes `grad_x = grad_out @ dequant(CB·SCB/127)` in fp16. The activation rounding is not differentiated, so this is effectively an STE.
- INT4 computes in fp16 against dequantized NF4 weights (`loader.py:501-505`).
- R-003 confirms the input gradients are finite at every precision.
- The fp32-bias guard exists only on the current branch.

---

## 3. Suspicious results

### 3a. Undefended INT8 clean (0.897) above FP32 (0.850) on Imagenette: a provenance artefact

`results/imagenette/phase1_results.csv` mixes two code versions:

| Rows | Timestamp | Code and conditions |
|---|---|---|
| fp32 and int4 (clean 0.85 / 0.844) | 2026-04-15T02:56–03:40Z | April code: `val_subset_size: 1000`, PGD-10, patch-100, eval batch 64 (`79387ec:configs/base.yaml:36,53,58`); HF `AutoModelForImageClassification` loader for INT4 (`c7ebf51:models/loader.py`); imagenette2-320 via Colab (`35b35f0:notebooks/colab_setup.ipynb:137-175`); **before the attack-normalisation fix `cb4adf7`**, whose message says "L-inf norms of ~2.1 instead of 0.031" |
| int8 (clean 0.897325 = 3522/3925) | 2026-06-08 | June code (`bac7982`), 3,925 images, `/kaggle/working/imagenette2` |

- All April values are multiples of 0.001, which fits n = 1000.
- An April INT8 row with clean 0.85 existed. It was deleted in `94203d2` and replaced in `bac7982`.
- **Same images, same code:** on the 500-image prefix, Phase 3 reports FP32 none = **0.894** and INT8 none = **0.894**.
- The stale rows survived because legacy resume keys only on `(model, compression, attack)` (`eval_phase1.py:162-170`).
- **Ruled out:**
  - A remap that differs per precision.
  - A missing `model.eval()` (`eval_phase1.py:333`, `loader.py:170`).
  - autocast (none in the repo).
- With threshold 0, INT8 would be expected to *lower* accuracy. TinyImageNet, from a single code era, shows FP32 0.8566 and INT8 0.855.

### 3b. AT makes INT8/INT4 worse against FGSM than no defense

| Dataset | Precision | none | AT | AT+KD | Assessment |
|---|---|---|---|---|---|
| Imagenette | INT8 | 0.388 | 0.426 | 0.425 | AT is better, not worse (same era) |
| Imagenette | INT4 | 0.565 (April) | 0.363 | 0.361 | Not a valid comparison (April vs June code) |
| TinyImageNet | INT8 | 0.0563 | 0.0244 | 0.0282 | Worse (same era, single seed) |
| TinyImageNet | INT4 | 0.145 | 0.127 | 0.131 | Worse (same era, single seed) |

Plausible code-level causes, ranked by evidence:
1. **Near-no-op training at INT8/INT4.** Only about 21k LayerNorm and bias parameters train, at lr 5e-6 and 1e-6. Under Adam, the total movement per parameter is roughly lr × steps: about 0.018 at Imagenette INT8 and 0.004 at INT4. Imagenette AT and AT+KD clean accuracy are identical to six decimals at INT8 (0.929172) and INT4 (0.899363), and two different objectives would not normally agree that closely. This cannot be checked further because no checkpoints exist. The INT8 clean jump 0.897 → 0.929 is not fully explained by a no-op.
2. **Gradient masking in the undefended quantized model (hypothesis).** On TinyImageNet, INT4 FGSM is 0.145 against FP32 0.055, while PGD is close to 0 everywhere. Small parameter updates could make the single-step gradient more informative and so make FGSM stronger. Item E4 tests this.
3. **Train/test perturbation mismatch.** July TinyImageNet training perturbations reached up to 2ε without projection, while evaluation uses ε measured from the clean image.
4. **Label-space shrinkage (Imagenette).** AT on 10-class labels pushes down the other 990 logits. That raises clean accuracy (0.894 → 0.985 at FP32) on top of any robustness effect.
5. **Low likelihood:**
   - Train/eval mode: DeiT-S has no BatchNorm, and dropout and drop-path are 0.
   - Remap mismatch: train and val share the remap.
   - Wrong checkpoint: rows were evaluated in-process right after the epoch-7 save, and directories are scoped by dataset since `0a0f7f5`.

---

## 4. Discrepancies with the Section 1 settings

Neither the code nor Section 1 was changed.

1. **Defense recipe (Imagenette).** Plain FGSM, 100% adversarial, with no random start and no mixing (`bac7982`). Section 1 describes FGSM-RS with 50/50 mixing.
2. **Trainable parameters.** About 21k at INT8/INT4, not 7.48M: the last 4 blocks stay quantized and only LayerNorm and biases train. FP32 matches (7,482,856).
3. **INT8 is not weight-only.** With threshold 0, activations are int8-quantized inside the GEMM, contrary to "activations stay full precision". INT4 matches: weight-only NF4 with fp16 compute.
4. **FGSM-RS step.** July: ε, unprojected. Current: 1.25ε, projected. Section 1 says "step ε, projected", which matches neither.
5. **KL direction.** The code computes KL(p_T‖p_S); Section 1 writes KL(p_S‖p_T).
6. **Imagenette remap.** Applied to labels, with a 1000-way argmax. Section 1 says it is applied to the logits.
7. **Normalisation location.** It happens in the dataloader, and torchattacks un-normalises internally (`set_normalization_used`). The patch attack does this by hand (`patch.py:84-89,121,139`). Section 1 says normalisation is inside a model wrapper. The two are functionally equivalent, since attacks still act in [0,1] pixel space (RESULTS_LOG R-003).
8. **Combined attack budget.** PGD projects around the FGSM output, not the clean image (`combined.py:57-58`), so the total L∞ distance reaches **2ε**. The patch then overwrites a block.
9. **Patch-row `clean_acc`.**
   - In phase 1 (`eval_phase1.py:402`) and AT+KD (`eval_phase2_atkd.py:593`) it is the full-set value; in AT (`eval_phase2_at.py:576-580`) it is the 500-image value.
   - The gap column always uses the 500-image clean, so for some rows `clean_acc − robust_acc ≠ robustness_gap`. Examples: Imagenette INT8 P1, 0.897 − 0.3 ≠ 0.594; FP32 AT+KD, 0.994 − 0.748 ≠ 0.248.
10. **Seeds.**
    - Evaluation RNG (PGD random start, patch location and init) is never seeded in `experiments/*.py`.
    - Data seed and training seed are the same `cfg.seed` (`adversarial_training.py:329`, `at_kd.py:339`).
    - In the harness, `attack_seed = seed + batch` collides across seeds (`seeding.py:86-102`).
11. **`methodology.md` errors.**
    - "Same 3,925 subset for all phases" (lines 252, 262) is false.
    - "Imagenette2-320" (line 27): the June config points at imagenette2.
    - "Activations are not quantized" (line 100) is wrong for INT8.
    - KL is written as S‖T (line 145).
    - "All randomness seeded" (lines 275-282) is false.
    - TinyImageNet is not described.
12. **Environment.** The GPU and bitsandbytes version for June and July were not recorded (`requirements.txt: bitsandbytes>=0.41.0`). The June INT8 run used a 1000-way head at batch 32, which fails on a T4 with bnb 0.50.2 (R-002), so June used a different setup from `requirements.lock`.
14. **Warmup.** The code holds epoch 1 at a constant lr/10 (a step schedule) and the comments call that "linear" (`adversarial_training.py:396-400`, `at_kd.py:412-416`). Section 1 says "1-epoch linear warmup". The `paper` recipe implements a per-step linear ramp; the `july_*` presets keep lr/10.
13. **Imagenette subsets match Section 1 only for June-era rows.** FGSM/PGD use 3,925 images (seeded randperm, seed 42). Patch and combined use the first 500 of that permutation, hard-coded at `eval_phase1.py:146-147` and `eval_phase3.py:104-106`.

---

## 5. Bugs that could affect reported numbers

None of these were fixed.

| # | What | Evidence | Impact |
|---|---|---|---|
| B1 | April Imagenette Phase-1 FP32 and INT4 rows | Commit `cb4adf7` message; `79387ec:attacks/fgsm.py:34-36`; `79387ec:attacks/patch.py:93-115` | 6 Phase-1 rows and `table1` are invalid, as are all Imagenette FP32/INT4 undefended-vs-defended comparisons and the abstract and intro numbers drawn from them (0.614, 0.192, 0.565) |
| B2 | Imagenette defended PGD robust accuracy = 0.000 in every cell | phase2 CSVs | Catastrophic-overfitting signature of plain FGSM AT. CLAUDE.md classes ASR = 1.0 as a bug. |
| B3 | Combined attack reaches 2ε | `combined.py:57-58` | Every Phase-3 "0.0" was measured at 16/255 plus a patch |
| B4 | Patch `clean_acc` / gap inconsistency | §4.9 | Table cells cannot be checked against each other |
| B5 | Legacy `--skip-training` reload | `eval_phase2_at.py:374-375`, `eval_phase2_atkd.py:380-381`, `eval_phase3.py:143-148`, `eval_phase2_at.py:363-366` | INT8 loads its state_dict after the first forward, which raises on bnb 0.50.2. INT4 stays on CPU without the bias guard. July numbers are unaffected because they were evaluated in-process. |
| B6 | Unseeded evaluation RNG | `patch.py:96-97,104`; no `manual_seed` in `experiments/` | Legacy PGD and patch numbers cannot be reproduced exactly |
| B7 | Training guardrail measures clean accuracy on augmented *training* images | `adversarial_training.py:426-432` | Minor |
| B8 | Imagenette table1 | `utils/paper_figures.py:682-715` | PSNR comes from the undefended model on 32 images and is copied to all defenses. The TinyImageNet table1 is stale: INT8/INT4 AT show "—" although the rows exist. |
| B9 | fig2 | `paper_figures.py:303,318,331` | Uses 32 images, PGD-10 and α = ε/4 |

---

## 6. Reproduction targets (E0)

| Cell | Committed value | Reproducible? |
|---|---|---|
| Imagenette FP32 undefended FGSM | 0.614 (clean 0.85) | **No.** April code with the normalisation bug, n = 1000. Retired. |
| Imagenette INT8 undefended clean | 0.897325 | Expected yes (3,925 images, June). The INT8 head padding is bit-identical (R-002). |
| Imagenette FP32 AT FGSM | 0.805605 | **No.** The checkpoint no longer exists and the training was unseeded. Retired. |
| TinyImageNet FP32 undefended FGSM | 0.0554 (clean 0.8566) | Expected yes, with `deit_small_ft.pt` |

User decision (2026-12-30): E0 runs the two reproducible cells. Imagenette Phase 1 at FP32 and INT4 is re-run under the current code (E2) and replaces the April rows.

## 7. Implementation plan

See the approved plan (Phases 1–2, with decisions B). Summary:
- Defense default is the Section 1 recipe: last 4 blocks + head dequantized to FP32 (7.48M trainable), FGSM-RS with step ε and projection, 50% mixing.
- The July behaviours are kept as `--recipe july_*`.
- All 12 defended models are retrained (R0).
- New behaviour is opt-in only.
- Results go to `results/<exp_id>/<run_name>/{metrics.json,preds.npz}`.
