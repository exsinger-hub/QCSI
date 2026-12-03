# CodeBrain

CodeBrain ([Wu et al., CVPR 2026](https://github.com/ycwu1997/CodeBrain)) is the second, independently designed MRI generator in *Recognized Is Not Removable* (Sections 4 and 6; supplement "Protocol and inference" and "Decomposition and target-free source value"). We trained it on BraTS 2023 with the official code and then froze it. The evaluation covers 224 training-disjoint BraTS 2023 patients: 176 meningioma (MEN) and 48 metastasis (MET), with eight cases per patient and 1,792 cases per family/severity/position cell. Five corruption families affect the first or second available input slot; the hidden target stays clean. This directory produces the per-case measurements used by the paper's analyses.

## Requirements

Python ≥ 3.10, PyTorch ≥ 2.0, NumPy, SciPy and PyYAML; pytest for the tests. This directory does not import `lso` or another experiment package.

```bash
python -m pip install 'torch>=2.0' numpy scipy pyyaml nibabel pytest
git clone https://github.com/ycwu1997/CodeBrain.git external/CodeBrain
git -C external/CodeBrain checkout c5d08bf6b2d15b12910d9a2f403d3d1524be4851
git -C external/CodeBrain apply ../../experiments/codebrain/training/codebrain_lso.patch
```

Set `codebrain_root` to the directory **containing `lib/codebrain.py`** (`external/CodeBrain/CodeBrain/code`). The adapter imports `CodeBrain` and `CodeBrain_Grader` from there.

## Data

Download the **2023 MEN and MET training data** from the [official BraTS 2023 challenge](https://www.synapse.org/Synapse:syn51156910) and convert them once with the shared converter (the same slices as MRI-A; see [`experiments/mria/README.md`](../mria/README.md#from-nifti-to-slices) for the exact recipe):

```bash
python experiments/prepare_brats_slices.py \
  --raw data/BraTS2023/BraTS-MEN-Train data/BraTS2023/BraTS-MET-Train \
  --out data/brats2023_slices --workers 16
```

```text
brats2023_slices/
  {t1n,t1c,t2w,t2f,seg}/train/BraTS-MEN-00004-000_<modality>_slice_038.npy
```

Images are 256 × 256 arrays in `[0,1]`; any nonzero segmentation value counts as lesion. Training, validation and evaluation membership comes from `configs/cohort224.json` (77 / 10 / 224 patients, disjoint at patient level including longitudinal sessions), not from the `train/` folder name.

At load time every channel goes through the border-16 transform: with `b` the median of the 16-pixel border, `x → clip((x − b)/(1 − b), 0, 1)`. Corruption is applied after this transform, without renormalization.

## Checkpoint

The frozen two-stage checkpoint is attached to the [v1.0.0 release](https://github.com/exsinger-hub/LSO/releases/tag/v1.0.0) as `codebrain_brats_grad_best.pth`:

```text
ed648ab877ed89f28b71012f18a1dad0c27c8fe29518155e77a2212c2655404f
```

It contains the `rec_model` and `grad_model` state dictionaries (`naf_dim=32`, `naf_depth=6`, FSQ levels `[8,8,8,5,5,5]`) and loads strictly; a uniform `module.` prefix is removed.

### Training it yourself

`training/` holds everything needed to retrain this checkpoint with the official CodeBrain code:

| File | Content |
|---|---|
| `train.txt`, `val.txt` | the 5,052 training slices (77 patients) and 647 validation slices (10 patients) |
| `build_dataset.py` | prepared slices → CodeBrain arrays `[t2f, t1n, t2w, t1c]` with the border-16 transform |
| `codebrain_lso.patch` | patch for upstream commit `c5d08bf`: TensorBoard optional, spatial augmentation disabled |
| `params_brats_lso.yaml` | CodeBrain configuration: all 14 training availability patterns, the four leave-one-out validation patterns |
| `train.sh` | stage 1 (reconstructor, batch 6 per GPU, 10,104 updates) then stage 2 (grader with the target hidden, batch 16 per GPU, 10,112 updates) on two GPUs |

```bash
python experiments/codebrain/training/build_dataset.py --slices data/brats2023_slices --out data/codebrain_brats
bash experiments/codebrain/training/train.sh external/CodeBrain data/codebrain_brats checkpoints/codebrain
```

Both stages keep CodeBrain's defaults (learning rate 5e-4, loss weights 5 / 20 / 0.1, seed 1337) and select the checkpoint with the best validation PSNR. The paper uses stage 2's `cb_grad_lso_BRATS_best.pth`. Training takes about 1.3 h (stage 1) plus 1.8 h (stage 2) on two RTX 4090s.

## Case construction

`prepare` selects tumor-maximum, nearest adjacent, and median-position slices for lesion-positive patients; lesion-negative patients use foreground-area quantiles. It enumerates targets, K=2/K=3 source sets, and designated roles, then uses the preserved hash ordering to select one case per target/cardinality. Evaluation rows are sorted by case ID; calibration rows retain patient/target/cardinality order. The `partition="train"` case field enters the case hash; it is not the patient's model-training assignment. The selected evaluation roles must match `configs/slice_roles.json`.

## Run from the repository root

Edit `experiments/codebrain/configs/full.yaml` to point to the prepared data, external implementation, checkpoint, and output directory. All paths are resolved against the current working directory. Choose an output volume with space for the JSONL files; model tensors and predictions are not retained as large image archives.

```bash
# Construct the evaluation and clean-training panels.
python -m experiments.codebrain.prepare --config experiments/codebrain/configs/full.yaml

# Fit input evidence using only the 77 model-training patients.
python -m experiments.codebrain.calibrate --config experiments/codebrain/configs/full.yaml

# Keep-all, label-informed deletion, zero-fill, and strongest-severity lattice.
python -m experiments.codebrain.intervene --config experiments/codebrain/configs/full.yaml

# Both positions: LSO, target utilities, residual baselines, and clean counterparts.
python -m experiments.codebrain.lso_forwards --config experiments/codebrain/configs/full.yaml

# Recreate the paired severity summary and position-0 H/V/U summary.
python -m experiments.codebrain.summarize --config experiments/codebrain/configs/full.yaml
```

Or run every step using:

```bash
bash experiments/codebrain/run_all.sh experiments/codebrain/configs/full.yaml
```

Each entry point accepts `--data-root`, `--out`, `--device`, `--codebrain-root`, `--checkpoint`, and `--cohort-file`. For example:

```bash
python -m experiments.codebrain.intervene \
  --config experiments/codebrain/configs/full.yaml \
  --data-root data/brats2023_slices \
  --codebrain-root external/CodeBrain/CodeBrain/code \
  --checkpoint checkpoints/codebrain_brats_grad_best.pth \
  --out experiments/codebrain/outputs/full --device cuda
```

Pass the same `--out` override to subsequent steps. `--position 0` or `--position 1` restricts intervention/LSO output; default is both. `--limit-cases N` selects the first N evaluation case IDs for a development run and must also be passed to the summary. It does not shorten the clean-training calibration. Steps overwrite their configured output files when rerun.

## Exact intervention and scoring conventions

The model's channel order is `[flair,t1,t2,t1ce]`, mapped from `[t2f,t1n,t2w,t1c]`. The available-source order in each case is preserved; position 0/1 indexes that order, not the model's channel order or an alphabetically sorted list.

Source removal omits a modality from the input mapping. `build_prior_volume` initializes all four channels to zero and fills only supplied sources, leaving the hidden target zero. Both the grader and reconstruction prior encoder receive this same tensor; there is no complete posterior. The returned membership mask is bookkeeping and is **never passed to either model**. Consequently, removal and keeping an all-zero source yield identical prior tensors, even though their masks differ. Every intervention checks this identity, and the first case checks separate zero/removal forwards; subsequent zero outputs reuse the identical deletion prediction. There is no independent mask-conditioned absence behavior to measure.

The grader applies sigmoid, counts values **strictly greater than 0.5**, maps counts to quantized codes using denominator `n` for even FSQ levels and `n-1` for odd levels, and decodes with the prior encoding. Predictions are clipped to `[0,1]`. Inference uses FP32, batch one, seed `20260726`, and deterministic PyTorch settings.

| Family | Severities | Physical parameters |
| --- | --- | --- |
| `motion` | .25, .5, .75, 1 | 3, 5, 7, 11 pixel directional rolling-average kernels |
| `noise` | .25, .5, .75, 1 | Gaussian sigma .02, .03, .04, .05 |
| `bias` | .25, .5, .75, 1 | amplitude .15, .30, .45, .60; bilinear 4 x 4 random field |
| `ghost` | .5, 1 | 12, 24 pixel vertical shift; `0.72*x + 0.28*roll(x)` |
| `resolution` | .5, 1 | stride 2, 4 decimation followed by nearest repetition |

Corruptions use a fixed per-case/source/family/severity seed and draw order. Motion uses circular `roll`, including wraparound. Severity zero is an exact identity in the library but is not added to the published corruption grid.

Quality `Q` is brain SSIM on `target > 0`, with whole-image SSIM and brain/whole PSNR also recorded. SSIM averages the full image's Gaussian SSIM map on the chosen support: window 11, sigma 1.5, reflective boundaries, data range 1, and no border crop. PSNR is in dB. Perfect-reconstruction PSNR is infinite on the position-0 path and capped at 120 dB on the position-1 LSO path. Nonfinite primary outcomes cause JSON output to fail rather than silently changing the metric. Missing lesion-only metrics are JSON `null`.

`H_i = Q_clean - Q_keep`, `V_i = Q_clean - Q_drop`, and `U_i = Q_drop - Q_keep = H_i - V_i`. **Positive utility means deletion helps.** The indifference margin for downstream analysis is `delta=0.002` in brain-SSIM units. Clean-source addition is not a separate published CodeBrain experiment; `V_i` measures the clean source's contribution against its removal reference.

Unary features are whole-image mean squared central-difference gradient, positive-intensity 10/50/90 percentiles, and positive foreground fraction. Each role's clean unique patient/slice/source feature vectors determine population mean/std (std floor `1e-6`). Relational evidence is median pairwise `1-SSIM` between singleton reconstructions, calibrated separately by target and K using `(raw-median)/max(1.4826*MAD,1e-6)`. All calibration uses the 616 clean training cases. K=2 relational scores tie by construction.

LSO reconstructs each observed pseudo-target with and without each candidate; it uses that **observed** image's positive support, including any corruption. `pseudo_scores` receives only observed inputs, without the hidden target or clean images. Nine scoring forwards yield `D_ij` and the midpoint median `U_hat_i` at K=3; K=2 is undefined and skipped. Target outcomes and evidence are computed separately. Residual baselines are `residual_self[i]=1-pseudo_keep[i].ssim_brain` and the median of other sources' residuals. Signed-utility regression and mixture threshold fitting consume these outputs in `experiments/analysis`.

## Outputs and paper mapping

All paths below are relative to `out`; they can be renamed in the YAML `files` mapping.

| Step | Output file | Paper table/figure | Reference file in `results/` |
| --- | --- | --- | --- |
| `prepare` | `manifests/evaluation.jsonl`, `manifests/calibration.jsonl` | Protocol; eight cases/patient | `cohort224/codebrain/calibration_selection.json`, `lso_decomposition/codebrain_preparation.json` |
| `calibrate` | `calibration.json` | Input-only evidence; supplement protocol | `cohort224/codebrain/calibration.json` (scientific fields) |
| `intervene` | `interventions.jsonl` | Cross-generator effects (Table 1); severity/local-metric checks | `codebrain/endpoints.json`, `cohort224/codebrain/new224.json` |
| `intervene` | `clean.jsonl`, `codebrain_decomposition_rows.jsonl` | Removability map (Fig. 4); supplement decomposition table | `lso_decomposition/codebrain_decomposition.json`, `review_checks/e4_codebrain_position0.json` |
| `lso_forwards` | `codebrain_lso_position0.jsonl` | Matched LSO policies (Table 4) | `lso_decomposition/codebrain_lso_evaluation.json` |
| `lso_forwards` | `codebrain_lso_position1.jsonl` | Supplement CodeBrain position 1 | `checkpoints_mixtures/codebrain/A8_results.json` |
| `lso_forwards` | `codebrain_clean_lso.jsonl`, `codebrain_source_rows.jsonl` | Residual/signed-utility baselines; clean/corrupt mixture calibration | `baselines/codebrain_evaluation.json`, `checkpoints_mixtures/A7_codebrain.json` |
| `summarize` | `endpoints.json` | Cross-generator table and severity cells | `codebrain/endpoints.json` |
| `summarize` | `e4_codebrain_position0.json` | Figure 4, removability map | `review_checks/e4_codebrain_position0.json` |

The last two files have the same complete key structure as their reference JSON files, including bootstrap metadata. Their source paths and digests describe the newly generated files. Confidence intervals use 10,000 unstratified patient draws, seed 2027, and percentile 95% bounds, preserving these two specific summaries. Full decomposition AUROCs, detection AUROCs, lattice policies, nested folds, and mixture analyses are intentionally left to `experiments/analysis`; do not use these simple summaries in place of their distinct analysis protocols.

Expected full-run counts: 1,792 evaluation cases; 616 calibration cases; 57,344 intervention and decomposition rows; 1,792 clean quality rows; 14,336 LSO cases and 43,008 candidate-source rows **per position**; 896 clean K=3 LSO cases; 86,016 combined candidate-source rows. At severity 1 the lattice contains 3 nonempty subsets for K=2 or 7 for K=3.

### Per-case schema

JSONL contains one JSON object per line. Case identifiers and source ordering remain stable across stages.

| File | Identity columns and measurements |
| --- | --- |
| `interventions.jsonl` | Unique key `(case_id,family,position,severity)`; `subject_id`, `slice_k`, `target_modality`, `k_inputs`, ordered `sources`, `designated_source`; `keep`, `drop`, `zero`, `delta`; optional strongest-severity `lattice`, `evidence`, `clean_evidence`; strongest-noise `local_keep`, `local_drop`, `lesion_pixels`; `intervention` stores the corruption seed and physical source identity. |
| `clean.jsonl` | Unique `case_id`; `subject_id`; `clean` quality dictionary. |
| `codebrain_decomposition_rows.jsonl` | Same intervention key; `k_inputs`; `clean`, `keep`, `drop`; `metrics[metric_name]` contains `H`, `V`, `U`, `H_gt_V`, `headroom_only_repair_can_reach`, and `identity_abs_error`; `evidence` is `null`, matching the decomposition input. |
| `codebrain_lso_position*.jsonl` | Same intervention key; `target`, ordered `sources`, `designated_source`; `lso[source][metric]`, `pseudo_effects[candidate][pseudo_target][metric]`, `pseudo_keep[pseudo_target][metric]`, `pseudo_single[candidate][pseudo_target][metric]`, `utility[source][metric]`, `keep`, `evidence`, and per-source residuals. `target_access_for_estimator=false`. |
| `codebrain_clean_lso.jsonl` | `clean_key` identifies patient/slice/target/ordered sources; `case_id` joins to corrupted rows. Contains the same scores, outcomes, and evidence computed on unmodified inputs; `seed=null` identifies the single frozen checkpoint. |
| `codebrain_source_rows.jsonl` | Unique key `(case_id,family,position,severity,source)`; `corrupted` is a construction label for analysis only; candidate `lso`, `utility`, `evidence`, both residuals, and `keep`; matching `clean_*` values and `clean_key` support paired mixture analysis. No learned probabilities or thresholds are fitted here. |

Legacy quality keys are `masked_ssim`, `masked_psnr`, `ssim`, and `psnr`; their named equivalents are `ssim_brain`, `psnr_brain`, `ssim_whole`, and `psnr_whole`. SSIM, H/V/U, and LSO use raw units, not percentages or values multiplied by 1,000. PSNR and its differences are dB. `evidence[source]` contains unitless `unary`, calibrated `relational`, and `relational_raw`. All source utility dictionaries use delete minus keep.

Local metrics retain lesion-bounding-box SSIM (16-pixel padding), lesion MAE, two-iteration dilation/erosion Sobel-boundary error, normalized LoG HFEN (sigma 1.5), and the raw high-frequency retention ratio. A downstream gain in the retention metric is `abs(keep_ratio-1)-abs(drop_ratio-1)`, not `drop_ratio-keep_ratio`.

## Compute and tests

Component timings on one RTX 4090, FP32, batch one: clean-training calibration 264 s; keep/delete sweep with the strongest-severity lattice about 1.3 h; 1,792 clean forwards 74 s; position-0 LSO 1.8 h; position-1 LSO 2.1 h; clean LSO and baselines 446 s. CPU is supported for testing.

```bash
python -m pytest experiments/codebrain/tests -q
```

The smoke test creates synthetic `.npy` files in the same modality/split layout and a tiny fake CodeBrain clone in a temporary directory. It executes every CLI stage on CPU, both positions and all five families, checks exact corruption/normalization reference values, published case IDs, strict checkpoint compatibility, target hiding, nine-forward LSO, utility signs, and reference JSON schemas. It needs no real images, network access or checkpoint.
