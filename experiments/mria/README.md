# MRI-A

MRI-A is the BraTS 2023 MEN/MET testbed in *Recognized Is Not Removable*, Sections 3–4 and 6 and the supplement's “Protocol and inference” and “Decomposition and target-free source value.” A shared convolutional encoder pools a source set by its mean and population variance; a FiLM decoder reconstructs any disjoint target contrast. The paper evaluates seeds 21/22/23 on 224 patients, with six corruption families, true source deletion, clean-source addition, and a seven-action subset lattice. LSO reconstructs observed source contrasts as pseudo-targets without accessing the held-out target.

This directory is self-contained and does not import `lso` or another experiment package. It starts from the official BraTS 2023 NIfTI downloads and ends with the per-case JSONL files consumed by `experiments/analysis`.

## Data and installation

Obtain the **2023 preoperative meningioma (MEN) and brain metastasis (MET) training data** through the [official BraTS 2023 Synapse project](https://www.synapse.org/Synapse:syn51156910) ([MEN paper](https://doi.org/10.1038/s41597-024-03350-9), [MET paper](https://arxiv.org/abs/2306.00838)). Access follows the dataset's registration and terms; images are not redistributed here.

Python 3.10 or newer is required. Install PyTorch 2.0 or newer for your CPU/CUDA platform, then:

```bash
python -m pip install numpy scipy pyyaml nibabel pytest
```

The published runs used PyTorch 2.1.2 with CUDA 11.8.

### From NIfTI to slices

Extract the downloads so that `data.raw_root` (a folder or a list of folders) contains the patient volumes. Both the per-patient layout of the official archives and a per-modality layout are found automatically:

```text
data/BraTS2023/BraTS-MEN-Train/BraTS-MEN-00004-000/BraTS-MEN-00004-000-{t1n,t1c,t2w,t2f,seg}.nii.gz
data/BraTS2023/BraTS-MET-Train/BraTS-MET-00002-000/BraTS-MET-00002-000-{t1n,t1c,t2w,t2f,seg}.nii.gz
```

```bash
python -m experiments.mria.prepare --config experiments/mria/configs/paper.yaml
```

This converts the 866 patients listed in `configs/patients.json` (700 MEN + 166 MET) with [`experiments/prepare_brats_slices.py`](../prepare_brats_slices.py), the exact preprocessing used for the paper. Its output is bit-identical to the slices behind all reported numbers:

| Step | Operation |
|---|---|
| slices | axial z = 37 … 116 (middle 80 of 155) |
| size | zero-pad 8 px per side: 240 × 240 → 256 × 256 |
| t1c | `clip(x / P99.5(x), 0, 1)` per slice |
| t1n, t2f | `clip(x / P99(x), 0, 1)` per slice |
| t2w | `sigmoid((x − mean(x[x>0])) / std(x[x>0]))` per slice |
| seg | unchanged labels, uint8 |

Percentiles are taken over the padded slice in float32. The resulting `data.root` layout is:

```text
brats2023_slices/
  {t1n,t1c,t2w,t2f,seg}/train/BraTS-MEN-00004-000_<modality>_slice_038.npy
```

`train/` is only the storage folder: training, validation, calibration and evaluation membership comes from `configs/patients.json`. The converter needs about 9 GB of disk and a few minutes with 16 CPU workers.

### Released checkpoints

The three J0 synthesizers used in the paper (seeds 21/22/23, 3,000 steps) are attached to the [v1.0.0 release](https://github.com/exsinger-hub/LSO/releases/tag/v1.0.0):

| File | SHA-256 |
|---|---|
| `mria_J0_seed21.pth` | `ca37a17e412494dbccd85e144c3a5e3df84e9438e3136dcb457d94929cc907d9` |
| `mria_J0_seed22.pth` | `0912a94a59ab845dbe15718ecaa5381de131929d2cc7d8d4926cecc441872251` |
| `mria_J0_seed23.pth` | `fc57c0dc7f1888b41447545af64445f66d4ebc5eb74df40912463eec2dc4ecc1` |

Pass one with `--checkpoint` to skip training and run every inference step directly. Retraining with `train` reproduces them; new files also store optimizer and RNG state, so their hashes differ.

## Reproduction commands

Run commands from the repository root. Edit `configs/paper.yaml` to set `data.raw_root`, `data.root` and `out`. Relative paths are resolved from the working directory. Every command accepts `--config`, `--data-root`, `--out`, `--device`, `--seed`, `--checkpoint`, and `--endpoint`; inference also accepts `--limit` for development. Use the same output directory throughout a run.

```bash
# NIfTI -> slices for the 866 listed patients.
python -m experiments.mria.prepare --config experiments/mria/configs/paper.yaml
# Fixed patient membership, 12,000 clean training cases, and 63-patient validation.
python -m experiments.mria.data --config experiments/mria/configs/paper.yaml
# Evaluation cases, deterministic donors, slice roles and unary reference.
python -m experiments.mria.cases --config experiments/mria/configs/paper.yaml
# Repeat training and inference for seeds 21, 22 and 23.
python -m experiments.mria.train --config experiments/mria/configs/paper.yaml --seed 21
python -m experiments.mria.intervene --config experiments/mria/configs/paper.yaml --seed 21
python -m experiments.mria.lattice --config experiments/mria/configs/paper.yaml --seed 21
python -m experiments.mria.replacement --config experiments/mria/configs/paper.yaml --seed 21
python -m experiments.mria.lso_forwards --config experiments/mria/configs/paper.yaml --seed 21
python -m experiments.mria.lso_forwards --config experiments/mria/configs/paper.yaml --seed 21 --clean
python -m experiments.mria.checkpoint_eval --config experiments/mria/configs/paper.yaml --seed 21
python -m experiments.mria.checkpoint_eval --config experiments/mria/configs/paper.yaml --seed 21 --noise-sweep
python -m experiments.mria.latency --config experiments/mria/configs/paper.yaml --seed 21
python -m experiments.mria.summarize --config experiments/mria/configs/paper.yaml --seed 21 --kind families
python -m experiments.mria.summarize --config experiments/mria/configs/paper.yaml --seed 21 --kind noise
python -m experiments.mria.summarize --config experiments/mria/configs/paper.yaml --seed 21 --kind latency
```

For continuation, use the complete training checkpoint created by this code:

```bash
python -m experiments.mria.train --config experiments/mria/configs/paper.yaml --seed 21 --continue-training --resume experiments/mria/outputs/checkpoints/seed_21/step_3000.pth
python -m experiments.mria.checkpoint_eval --config experiments/mria/configs/paper.yaml --seed 21 --endpoint fixed
python -m experiments.mria.checkpoint_eval --config experiments/mria/configs/paper.yaml --seed 21 --endpoint secondary
python -m experiments.mria.lso_forwards --config experiments/mria/configs/paper.yaml --seed 21 --endpoint secondary
python -m experiments.mria.lso_forwards --config experiments/mria/configs/paper.yaml --seed 21 --endpoint secondary --clean
```

`fixed` selects step 74,000. `secondary` selects the best validation checkpoint before the stopping rule: evaluation every 1,000 steps, improvement threshold 0.0002, ten stale checks after step 10,000, and a cap of 100,000. Training still reaches the fixed endpoint if validation selection stops earlier. The published selected steps are 43,000 / 27,000 / 30,000 for seeds 21 / 22 / 23. Selection uses 50 clean source/target-set cases per validation patient and averages targets within each case, then cases within patient, then patients.

The released J0 files contain weights only. They support inference with `--checkpoint`; continuation to 74,000 steps starts from a checkpoint trained with this code, which also stores optimizer and RNG state. Ordinary training resume restores Adam, sampler position, and Python/NumPy/PyTorch RNG states. Keep batch size, worker count, seed, manifests, and model settings unchanged when resuming.

`bash experiments/mria/run_all.sh` lists and runs the complete sequence, including all three seeds and checkpoint comparisons. It can take many GPU hours. `bash experiments/mria/run_all.sh path/to/config.yaml` uses another configuration. Output files are written under `out`; running an inference step again replaces that step's outputs.

## Numerical protocol

Training uses 87 patients, 12,000 unmodified cases, Adam at 0.00028, batch eight, 3,000 steps, and whole-image L1 + (1 − SSIM). Target cardinalities are exactly 3,000 single-target, 6,000 two-target, and 3,000 three-target cases. The case generator uses NumPy seed 17 and the original draw order. Model seeds are 21/22/23. Token dropout is 0.2; inactive parameters and their initialization remain for checkpoint/RNG compatibility. Training SSIM retains its original zero padding, whereas evaluation SSIM uses reflective boundaries.

`configs/patients.json` stores the fixed memberships. The 224 evaluation patients are the original 12 MEN + 12 MET plus 100 additional patients from each cohort, ranked with the original hash salt. All additional patients exclude the training and development patients, including their longitudinal sessions. The 63 remaining development patients supply validation and the original unary reference; this preserves the implemented calibration population even though the paper describes clean training calibration more generally.

Slice roles are the largest tumor-area slice, its nearest distinct neighbor, and the remaining slice closest to the median eligible index. Ties prefer the smaller index. Hidden-corruption cases use all three roles; noise, motion, bias, and regional dropout use the tumor-max role. Every target and designated source is enumerated. The main K=3 grid contains 120 rows per patient: 36 swap, 36 misregistration, and 12 each of the other four families. `position` in the per-source outputs is the actual index in the ordered input list.

| Family in output | Transformation and levels |
|---|---|
| `subject_swap` | Nearest same-cohort nonrecipient donor in relative slice position, foreground fraction, foreground mean and standard deviation; deterministic hash ties; severity 1 only. Donors come from the fixed calibration patients. |
| `misregistration` | Deterministic ±3/±6-pixel translations and ±2° rotation; inverse affine map, linear interpolation, zero outside; severity 1 only. |
| `regional_dropout` | Deterministic 64 × 64 zero rectangle in a 256 × 256 slice; severity 1 only. |
| `motion` | Circular-shift mean along a randomly chosen row/column axis; kernels 3/5/7/11 at severity .25/.5/.75/1. |
| `noise` | Gaussian sigma .02/.03/.04/.05 at severity .25/.5/.75/1. |
| `bias` | Multiplication by 1 + amplitude × a bilinearly interpolated 4 × 4 uniform field; amplitudes .15/.30/.45/.60. |

Corruptions are clipped to [0,1], without subsequent normalization. Swap, misregistration and regional dropout have a single severity. The noise control additionally uses sigma .10/.15/.20 and matches attainable SNR targets 12/18/24/30 dB for T1n → T2w. The checkpoint summary labels the pooled designated slots `position=0`; the `source` field identifies each actual designated contrast.

Evaluation brain support is `(t1n > 0) | (t1c > 0) | (t2f > 0)` from the clean case, fixed across actions and targets. T2w is excluded because its background is nonzero. Brain SSIM averages the full reflective SSIM map on this support: 11 × 11 Gaussian window, sigma 1.5, constants 0.01² and 0.03², range one, no border crop. Brain PSNR is in dB. The original lattice metric has no MSE floor; later checkpoint comparisons retain their 1e-12 floor. Predictions are not clipped after generation.

LSO uses `observed_pseudo_target > 0`, including its corruption, and computes nine scoring forwards at K=3 before the target action. Its midpoint median is the mean of two effects. K=2 LSO raises an error because leave-two-out would have empty input. True deletion changes membership; zero-fill retains the role and changes its image to zero. The all-zero reference is an anchor for the attribution calculation, not an executable empty-input action.

## Outputs and analysis interface

Expected full-population counts are 26,880 base cases and 51,072 supported case/severity rows **per seed**, or 80,640 base and 153,216 severity rows across three seeds. LSO produces 459,648 candidate-source rows across seeds. Clean LSO deduplicates `(patient, slice, target, ordered sources)`: 2,688 rows per seed. The base family mixture is 30% swap, 30% misregistration and 10% each other family; pooling the expanded severity grid has different weights.

All JSONL records are one case (and, where applicable, severity) per line. Core identity fields are `case_id`, `subject_id`, `seed`, `family`, `severity`, `sources`, and `designated_source`; source order is significant. Keep the join key `(seed, case_id, family, severity)` intact. Clean records also carry a stable `clean_key` and `representative_case_id` for mixture alignment.

| File/field | Shape and meaning |
|---|---|
| `interventions_*.jsonl` | `keep`, `clean_keep`: metric dictionaries; `drop[source]`, `utility[source]`, `H[source]`, `V[source]`: source/metric dictionaries. |
| `lattice_*.jsonl` | `lattice[ordered_roles_joined_by_+]`, `zero_fill[source]`, `empty_all_zero_reference`, `loo_utility`, `zero_utility`, `shapley`, `oracle`, `fidelity`, `severity`, `clean_full`, `evidence`. `zero_lattice` additionally exposes all seven zero-fill subsets. |
| `replacement_*.jsonl` | `keep_all`, plus `interventions[source]` with `native_removal`, `zero_fill`, `conditional_replacement` and `is_corrupted`; directly usable by the cohort analysis. |
| `addition_*.jsonl` | Every nonempty clean subset-to-superset edge: `sources`, `added_source`, `expanded_sources`, `before`, `after`, `addition_gain`. Select cardinalities before aggregation. |
| `lso_*.jsonl`, `clean_lso_*.jsonl` | Intervention fields plus `lso[source][metric]`, `pseudo_effects[candidate][pseudo_target][metric]`, `pair_metrics`/`pseudo_keep`, `pseudo_single`, and unary/relational `evidence`. Compatible with the original LSO inputs, with additional outcome fields. |
| `lso_*.csv`, `clean_lso_*.csv` | One candidate source per row: identity, target, source, actual source position, designated label, `U`, `H`, `V`, `U_hat`, PSNR utilities, unary, relational, and own-source residual. |
| `families_*.jsonl`, `noise_*.jsonl` | Original checkpoint schema: `patient`, `case_id`, `model`, `seed`, `endpoint`, `family/severity` or `sigma/target_snr_db`, `source`, `target`, `k`, `keep`, `clean`, `drop`, `U`, `H`, `V`. Unattainable SNR rows retain `status=UNREACHABLE`. |
| `latency_*.json` | `samples` with per-patient/repetition timing in milliseconds; preparation, forward device/wall, transfer, metric CPU, action, and scoring-plus-action measured separately. |

For quality Q, **U = Q_drop − Q_keep; positive means deletion helps**. H = Q_repaired − Q_keep and V = Q_repaired − Q_drop, so U = H − V. Repair replaces only the candidate by its clean counterpart; for an already clean candidate H is zero. SSIM values and differences are dimensionless; PSNR and its differences are dB. `U_hat` is the target-free LSO estimate in SSIM units. The analysis indifference margin is δ = 0.002: harmful source U > δ, useful source U < −δ; a chosen deletion is harmful when its U < −δ. `own_source_residual = 1 − pair_metrics[source].ssim_brain` is input-only. Binary labels and clean counterfactuals are never inputs to LSO.

`summarize.py` emits the reference checkpoint cell/latency schemas. Its percentile intervals preserve 10,000 patient draws, seed 2027, MEN/MET stratification, and paired weights. Learned policies, threshold selection, detection/benefit AUROCs, equal-family weighting, decomposition correlations and final paper tables belong to `experiments/analysis`; consume these per-case records rather than treating slices or seeds as independent patients.

For the main clean-source addition row, use the clean **two-source to three-source** edges. Equivalently, on the `role=core` lattice rows, subtract designated-source removal quality from `clean_full`; the original table averages those paired values within patient. Do not pool the additional singleton-to-pair edges into that table row.

| Step | Output file, relative to `out` | Paper table/figure | Reference file in `results/` |
|---|---|---|---|
| `data`, `cases` | `manifests/*.jsonl`, `cohort.json`, `slice_roles.json`, `unary_reference.json` | Intervention protocol; all MRI-A results | `lso_decomposition/mria_preparation.json` (population counts) |
| `train` | `checkpoints/seed_*/step_3000.pth` | Main MRI-A results | `mria/endpoints.json` |
| `intervene` | `per_case/interventions_*`, `addition_*` | Table 1; removability figure | `mria/endpoints.json`, `lso_decomposition/mria_decomposition.json` |
| `lattice` | `per_case/lattice_*.jsonl` | Subset/oracle and absence-interface supplement | `mria/lattice_summary.json`, `mria/endpoints.json` |
| `replacement` | `per_case/replacement_*.jsonl` | Conditional-replacement supplement | `cohort224/mria/new224.json` |
| `lso_forwards` | `per_case/lso_*.jsonl` and CSV | Table 4, family and oracle-ranking supplement | `lso_decomposition/mria_lso_evaluation.json`, `review_checks/e2_mria_designated_oracles.json` |
| `lso_forwards --clean` | `per_case/clean_lso_*` | Clean-input, residual and mixture-calibration supplement | `baselines/mria_evaluation.json`, `checkpoints_mixtures/A7_mria.json` |
| `train --continue-training` | `step_74000.pth`, `secondary_best.pth`, `validation.json` | Fixed-budget and selected-checkpoint supplement | `checkpoints_mixtures/A2_mria_21_validation.json` (same validation JSON schema) |
| `checkpoint_eval`, `summarize --kind families` | `per_case/families_*`, `summaries/families_*.json` | Fixed-budget supplement | `checkpoints_mixtures/mria/A2_mria_21_74000_families_cells.json` (same summary schema) |
| `checkpoint_eval --noise-sweep`, `summarize --kind noise` | `per_case/noise_*`, `summaries/noise_*.json` | Matched-noise/SNR supplement | `checkpoints_mixtures/mria/A1_mria_21_original_cells.json` (same summary schema) |
| `latency`, `summarize --kind latency` | `per_case/latency_*`, `summaries/latency_*.json` | Section 6 LSO cost | `checkpoints_mixtures/mria/A1_mria_21_original_latency.json` (same summary schema) |

The 24-patient `mria/lattice_summary.json` and the enlarged 224-patient `mria/endpoints.json` have different populations. To reconstruct the smaller lattice population, set `cases.additions_per_cohort: 0` in a separate configuration/output directory.

## Compute and tests

Training one J0 seed takes about 13 minutes (batch eight, 5.25 GiB peak memory). The 224-patient lattice evaluation takes 6.4 hours for all three seeds on an RTX 4090, and the LSO stage about 2 hours per seed. Corruptions are generated on the fly, so no corrupted image arrays are stored.

On the recorded RTX 3090, batch-one device forwards averaged 6.44 ms for keep-all and 46.87 ms for LSO. The 47 ms in the paper is device scoring time; LSO scoring plus the target action takes about 128 ms wall time including CPU metrics.

```bash
python -m pytest experiments/mria/tests -q
```

The synthetic CPU test covers preparation, split construction, all families, training, exact continuation, validation selection, deletion/addition, all subsets, zero-fill, LSO's nine forwards and target isolation, clean mixture inputs, noise/SNR controls, latency and summary schemas. It uses reduced model widths and 32 × 32 synthetic slices; the paper configuration keeps the original architecture and 256 × 256 images. A separate checkpoint-layout test checks all original state-dictionary names and shapes.
