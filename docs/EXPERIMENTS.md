# Revision experiments: what each queue item runs

Run counts are queue lines, from `bash queues/make_queues.sh`. **18 models** means 2 datasets × 3 precisions × {none, AT, AT+KD}; the defended models are the R0 retrains with the Section-1 `paper` recipe. All evaluation subsets come from `--data-seed 42`, the legacy permutation of `experiments/eval_phase1.py`:
- "full" is all images (Imagenette 3,925 / TinyImageNet 10,000);
- "500" is the first 500 of that permutation (patch and combined);
- "1000" is the first 1,000 (E5).

Training seeds never change the evaluated images.

| Item | exp_id | Tier | Runs | What |
|---|---|---|---|---|
| E0 | `E0_repro` | 1 | 2 | Imagenette INT8 undefended clean; TinyImageNet FP32 undefended FGSM. `make_tables.py --check-e0` vs the committed CSVs, ±0.005. The other two cells in the task (Imagenette FP32 FGSM, FP32 AT FGSM) are retired as non-reproducible; see `docs/AUDIT.md` §6. |
| R0 | `R0_train` | 1 | 12 | Retrain AT and AT+KD × 3 precisions × 2 datasets, `paper` recipe, train seed 42 |
| E1 | `E1_clean` | 1 | 18 | Clean accuracy, full set. The 500-prefix value is read from the E2 patch runs on identical indices. |
| E2 | `E2_main` | 1 | 54 | FGSM, PGD-20 (full), patch (500) on the 18 models, with per-image predictions. Undefended Imagenette FP32/INT4 replace the April rows. |
| E2 legacy | `E2_legacy` | 1 | 24 | The 6 July TinyImageNet checkpoints × {clean, FGSM, PGD, patch}. Appendix only; `make_tables.py --check-legacy` compares them with the CSVs. They feed no main table. |
| E3 | `E3_efficiency` | 1 | 18 | Bytes (incl. bnb state), state_dict size, peak memory at batch 1/64, batch-1 latency (median, p90), batch-64 throughput |
| E4a | `E4a_cosine` | 1 | 12 | Input-gradient cosine vs the FP32 fake-quant twin, plus zero/NaN fractions; INT8/INT4, undefended and defended |
| E4b | `E4b_pgdloss` | 1 | 22 | Per-step PGD loss on 64 images: 18 models, plus 4 runs on the fake-quant twin |
| E4c | `E4c_transfer` | 1 | 2 | One process per dataset: PGD-20 on FP32 undefended, evaluated on all 6 INT8/INT4 models. Transfer ASR > white-box ASR is flagged in the table. |
| E4d | `E4d_logits` | 1 | 4 | FP32 vs INT8 (and INT4) logits on 100 images, plus a dtype/autocast trace |
| E5 | `E5_sweep` | 1 | 144 | ε ∈ {1,2,4,8}/255 × {FGSM, PGD-10 with α = 0.25ε} × 18 models, 1,000 images |
| E6 | `E6_patch_fixed` | 1 | 18 | Patch at the fixed location (`revision.yaml patch.fixed_offset`, default (96,96)), otherwise identical to the paper's patch. The random-location runs are the E2 patch runs. |
| E7 | `E7_combined` | 3 | 36 | Combined attack × 18 models, at both the paper budget (can reach 2ε) and with `--combined-project-clean` (ε around the clean image) |
| E8 | (CPU) | after each tier | — | `scripts/stats.py`: paired bootstrap 95% CIs (10,000 resamples), exact McNemar, Holm correction within each table |
| T1 | `T1_co_ablation` (+ `R0_train`) | 1 | 2 | Imagenette FP32 AT, three variants: (a) plain FGSM without mixing and (b) FGSM-RS without mixing are trained here; (c), the paper recipe, IS the R0 run `R0_train/imagenette_fp32_at_paper_s42` (identical config and seed). Clean / FGSM / PGD-10 are logged per epoch on a 500-image held-out train slice in every variant. The INT8 variant (c) is `R0_train/imagenette_int8_at_paper_s42`, so no extra run is needed. |
| T2 | `T2_robust_teacher_train` / `_eval` | 1 (Imagenette), 3 (TinyImageNet) | 3 + 39 each | AT+KD with teacher = R0 FP32 AT. Evaluated with FGSM, PGD-20, patch (random and fixed) and the E5 sweep. KD input: the same mixed batch the student trains on, with adversarial examples crafted against the student, as in the July code. |
| T3 | `T3_pgd_at_train` / `_eval` | 1 (Imagenette), 3 (ε = 4/255 and TinyImageNet) | 2 + 26 (tier 1) | PGD-3 AT, α = 2.5ε/3, 50% mixing; otherwise the same as R0 AT. Same evaluation as T2. |
| T4 | `T4_seeds_train` / `_eval` | 2 | 8 + 24 | Train seeds 43 and 44 for AT and AT+KD at FP32/INT8 (Imagenette). FGSM, PGD-20, patch on the seed-42 subsets. |

## Deviations from the published pipeline

Each was chosen by the user on 2026-12-30; details are in `docs/AUDIT.md`.

- **Defended models use the Section-1 recipe.**
  - The last 4 blocks + head are dequantized to FP32 (7.48M trainable at every precision). The July models trained ~21k params at INT8/INT4.
  - FGSM-RS uses step ε **with** projection.
  - Warmup is a 1-epoch linear (per-step) ramp. July held epoch 1 at a constant lr/10.
  - Loss is ½CE(clean) + ½CE(adv).
  - A 500-image held-out train slice is excluded from training.
  - The `july_imagenette` / `july_tiny` presets reproduce the old behaviour.
- **Dequantized INT8 blocks no longer int8-quantize their activations.** bnb `Linear8bitLt` at threshold 0 did. Defended INT8/INT4 models are therefore mixed precision; E3 measures this.
- **KD direction is KL(p_T‖p_S)**, as in the code. The paper text's KL(p_S‖p_T) is a typo to fix in the manuscript; `--kd-direction s_t` is available.
- **Learning rates per precision are unchanged from `base.yaml`** (1e-5 / 5e-6 / 1e-6), although at INT8/INT4 the trainable blocks are now FP32. They were not re-tuned (ground rule 4).
- **Evaluation-attack randomness is seeded per batch** (`--attack-seed 0`). July was unseeded.
- **The prediction rule stays the 1000-way argmax for Imagenette.** A 10-logit-restricted rule is stored alongside it (`restrict10`).
