# IXI: natural source value and synthetic interventions

IXI uses T1, T2, and PD scans from 577 healthy subjects at three hospitals, with 403/56/118 training/validation/test subjects. Each reconstruction holds out one contrast as the target and uses one or both remaining contrasts. The model has the MRI-A convolutional encoder, population mean/variance fusion, and FiLM UNet decoder, trained on unmodified images. This directory reproduces the paper's **Intervention Protocol**, **IXI: one label, opposite source value**, and supplementary protocol, natural-input controls, decomposition, augmentation, and training-budget comparisons.

This package is self-contained. It does not import `lso` or another experiment. The commands below start from the official IXI archives; the trained clean model is also available as a release asset (see [Released checkpoint](#released-checkpoint)).

## Data and installation

Obtain `IXI-T1.tar`, `IXI-T2.tar`, and `IXI-PD.tar` from the [official IXI dataset page](https://brain-development.org/ixi-dataset/). The dataset has no numbered release; the archives we used are dated 7 October 2014. IXI is distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/); acknowledge the official dataset source when using it.

The following values are recorded in `results/ixi/downloads_verified.json`. The split command verifies these checksums before extraction.

| Archive | Bytes | SHA-256 |
| --- | ---: | --- |
| IXI-T1.tar | 4,840,816,640 | `56bbe911fbe967f7d1b830a552995263bdba281e0a6eb78e62f1c38d88a946a9` |
| IXI-T2.tar | 3,853,445,120 | `39af50f87be8f7d0be2f166a64f5f59b5e43577255eb5613553dae37c348c2e4` |
| IXI-PD.tar | 4,068,966,400 | `c00124d2409b68f9800938ede547cff71cafb0d51e19bd5138d85a4c4e144130` |

Use Python 3.10 or newer. Install PyTorch with support for your CUDA device, then install the remaining dependencies:

```bash
python -m pip install -r experiments/ixi/requirements.txt
```

Dependencies are PyTorch, NumPy, SciPy, PyYAML, pandas, scikit-learn, SimpleITK, and pytest for testing. SimpleITK performs the original registration and NIfTI operations. The original numerical stack used PyTorch 2.1.2 with CUDA 11.8, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.3, scikit-learn 1.6.1, and SimpleITK 2.4.1. Use those numerical library versions when comparing closely with the frozen results; different CUDA kernels and library versions need not be bitwise identical.

Expected layout after downloading, before running the first command:

```text
data/ixi/
  downloads/
    IXI-T1.tar
    IXI-T2.tar
    IXI-PD.tar
```

`split` creates `raw/IXI002-Guys-0828-T1.nii.gz` and similarly named T2/PD files, plus `split.json`. `preprocess` creates:

```text
data/ixi/
  eligible.json
  preprocessing.json
  prepared/IXI002/
    images.npy          # eligible slices x [T1,T2,PD] x 256 x 256, float16
    masks.npy           # eligible slices x 256 x 256, uint8
    meta.json           # original axial indices, geometry, registration details
    brain_mask.nii.gz
    T1_to_T2.tfm
    T1_aligned.nii.gz
    T2_aligned.nii.gz
    PD_aligned.nii.gz
```

Only complete subjects enter the hospital-stratified split. Missing and duplicate contrasts are recorded in `split.json`; preprocessing failures retain their original split and are listed in `preprocessing.json`. The reference has 67,370 eligible slices. Approximate T2 brain support includes Otsu thresholding, the largest component, morphological cleanup, axial convex hulls, and erosion. It is not a tissue segmentation. Normalization is per contrast and per slice before float16 storage; no denoising or bias correction is applied.

## Released checkpoint

The clean IXI model used in the paper (74,000 steps, best validation brain SSIM) is attached to the [v1.0.0 release](https://github.com/exsinger-hub/LSO/releases/tag/v1.0.0) as `ixi_setsynth_best.pt` (SHA-256 `85041ff3a9df74d49236f39ed75bf0711591e5ab3fb25abaf26c954a23b88864`). It stores the model weights only. Place it at `<out>/train/best.pt`, or pass it with `--checkpoint`, to run `evaluate` and the analyses without training.

## Run from the repository root

All paths and experiment settings are in `configs/`. Relative paths are resolved from the working directory. Edit `paths.data_root` and output/checkpoint paths for your storage, or use `--data-root`, `--out`, `--checkpoint`, and `--device`. Prepared data paths are relative to `data_root`; training, evaluation, and analysis paths are relative to `out`. Cross-run baseline and budget-checkpoint paths are explicit YAML entries and are not changed by `--out`.

```bash
python -m experiments.ixi.split --config experiments/ixi/configs/paper.yaml
python -m experiments.ixi.preprocess --config experiments/ixi/configs/paper.yaml
python -m experiments.ixi.train --config experiments/ixi/configs/paper.yaml
python -m experiments.ixi.evaluate --config experiments/ixi/configs/paper.yaml
python -m experiments.ixi.analyze --config experiments/ixi/configs/paper.yaml
python -m experiments.ixi.decompose --config experiments/ixi/configs/paper.yaml
```

Training uses seed 2027, Adam at 0.00028, effective batch 8, microbatch 4, BF16 inference/training on CUDA, and FP32 loss. It samples a subject, slice, joint flips, target, source count, and source permutation in the original order. It evaluates all nine target/subset combinations on eight validation slices per patient every 1,000 steps; the highest patient-macro brain SSIM wins, with earliest ties. A separate improvement anchor controls stopping after ten checks without a 0.0002 improvement, after at least 10,000 steps. The original run stopped at 84,000 and selected 74,000. A budget reached before saturation is reported as incomplete.

`--resume` on `train` restores the optimizer, scheduler, sampler, augmentation RNG when applicable, and Torch RNG states from `train/latest.pt`. Start other runs with a distinct output directory. Existing per-case evaluation files are not silently mixed with new outputs. `--steps` explicitly selects a fixed training endpoint; `--draws` changes summary bootstrap draws. Small values are for execution checks, not comparisons with the paper.

For the augmentation check:

```bash
python -m experiments.ixi.train --config experiments/ixi/configs/augmentation.yaml
python -m experiments.ixi.evaluate --config experiments/ixi/configs/augmentation.yaml
python -m experiments.ixi.compare_augmentation --config experiments/ixi/configs/augmentation.yaml
```

Augmentation applies one of Gaussian noise, smooth multiplicative bias, or directional averaging with probability 0.35 independently to each present source, using a separate RNG seeded at 2027. It does not clip or renormalize augmented sources. The target stays unmodified. The comparison pairs exact subject, case, source slot, axial slice, target, family, severity, and donor; uncertainty resamples patients.

For the checkpoint-budget and matched-SNR check:

```bash
python -m experiments.ixi.train --config experiments/ixi/configs/short.yaml
python -m experiments.ixi.budget --config experiments/ixi/configs/budget.yaml --endpoint 3000
python -m experiments.ixi.analyze_budget --config experiments/ixi/configs/budget.yaml --endpoint 3000
python -m experiments.ixi.budget --config experiments/ixi/configs/budget.yaml --endpoint 74000
python -m experiments.ixi.analyze_budget --config experiments/ixi/configs/budget.yaml --endpoint 74000
```

The short model starts fresh with the same seed and training recipe. Its endpoint is `latest.pt` at 3,000 steps; the long endpoint is the original validation-selected `best.pt` at 74,000. The noise grid is sigma 0.02/0.03/0.04/0.05/0.10/0.15/0.20. Matched SNR uses the T1 source for a T2 target at 12/18/24/30 dB; the bounded search and reachable/unreachable handling are preserved. Bias and ghosting use all four original severities. CUDA timing uses the first 16 sorted test patients, five warmups, and ten repetitions. For CPU execution set `budget.timing: false`; CPU arithmetic uses FP32.

`bash experiments/ixi/run_all.sh` lists and executes every step in this order.

## Measurements and output files

`evaluation/IXI*.jsonl` contains two source rows per case with keep-all, removal, zero-fill, conditional replacement, four image metrics, input-only evidence, and metadata. Natural rows also store clean-source addition. At the full grid there are 368,160 source rows: 5,664 natural and 362,496 synthetic, including 181,248 designated corrupted sources. Eight uniformly spaced slices cover all three targets and both designated source slots. Both singleton reconstructions and keep-all exhaust the nonempty two-source lattice.

For SSIM, signed utility `U = SSIM_remove - SSIM_keep` is positive when deletion helps. Corruption harm `H = SSIM_clean - SSIM_keep` and clean information value `V = SSIM_clean - SSIM_remove` satisfy `U = H - V`. Natural addition is the negative of natural deletion utility. The indifference margin is delta = 0.002. Brain SSIM averages the full-image 11x11 Gaussian SSIM map over the fixed mask; PSNR uses masked MSE and data range one. Whole-image sensitivity results are retained separately. Training SSIM keeps the original Torch reflection padding; evaluation keeps SciPy's reflection convention.

The synthetic families are noise, bias, motion, swap, misregistration, dropout, ghosting, and resolution, each at 0.25/0.5/0.75/1.0. The source code preserves the preliminary two random sign draws for every family, including noise. Same-site donors come only from training subjects, with relative axial position matched. There is no post-corruption renormalization.

Unary calibration uses only unmodified training inputs; relational calibration uses training singleton-reconstruction distances. Benefit prediction uses patient-grouped, site-stratified folds, training-fold standardization, logistic regression and ridge regression. Policies delete at most one source when its predicted probability is strictly above 0.5. Relational evidence is identical for both source slots: attribution AUROC is 0.5, while case detection can differ. **The LSO estimate is undefined for K=2**, so no IXI LSO estimate is manufactured.

The default summaries use 10,000 patient bootstrap draws with seed 2027. The original IXI analysis uses patient-mean Spearman associations; decomposition retains case-level Spearman correlations and patient-cluster AUROC intervals. The two statistical implementations are intentionally distinct. Undefined statistics are JSON null. Site/scanner comparisons are associations because hospital and scanner are confounded.

| Step | Output file | Paper table/figure or section | Reference file in `results/` |
| --- | --- | --- | --- |
| `split`, `preprocess` | `data/ixi/{split,eligible}.json` | Supplement: Protocol and inference | `ixi/{split,eligible}.json` |
| `train` | `train/{best,latest}.pt`, `validation.json` | Supplement: IXI protocol | Selected endpoint documented by `checkpoints_mixtures/IXI_74000_cells.json` |
| `evaluate` → `analyze` | `analysis/interventions.json` | IXI source interventions; supplementary severity curves | `ixi/interventions.json` |
| `analyze` | `analysis/designated_source_interventions.json` | Removal / zero-fill / replacement controls | `ixi/designated_source_interventions.json` |
| `analyze` | `analysis/{natural,synthetic}/all_source_interventions.json` | Supplement: IXI controls | `ixi/{natural,synthetic}/all_source_interventions.json` |
| `analyze` | `analysis/natural_quality.json` | IXI natural-source addition and deletion | `ixi/natural_quality.json` |
| `analyze` | `analysis/natural_site_comparisons.json` | Supplement: site associations | `ixi/natural_site_comparisons.json` |
| `analyze` | `analysis/detection.json` | Detection figure (Fig. 6), attribution table (Table 2) | `ixi/detection.json` |
| `analyze` | `analysis/{natural,synthetic}/benefit_cv.json` | Supplement: IXI policy table (Table S11) | `ixi/{natural,synthetic}/benefit_cv.json` |
| `decompose` | `analysis/ixi_decomposition.json` | Harm/information figure (Fig. 4), decomposition table (Table S2) | `lso_decomposition/ixi_decomposition.json` |
| `compare_augmentation` | `analysis/e1_paired.json` | Augmentation table (Table S12) | `review_checks/e1_paired.json` |
| `budget` → `analyze_budget` | `analysis/IXI_{3000,74000}_cells.json` | Budget table (Table S13) | `checkpoints_mixtures/IXI_{3000,74000}_cells.json` |
| `analyze_budget` | `analysis/A2_ixi_paired.json` | Paired training-budget effects | `checkpoints_mixtures/A2_ixi_paired.json` |
| `budget` → `analyze_budget` | `analysis/IXI_{3000,74000}_latency.json` | Supplement: inference cost | `checkpoints_mixtures/IXI_{3000,74000}_latency.json` |

Output paths in this table are relative to the configured output directory except preparation files. The summary keys and scientific nesting match the named references. Legacy digest metadata fields are retained as empty strings/dictionaries for schema compatibility; no digest sidecar files are required. `*_oof.json`, `patient_table.json`, and `ixi_decomposition_rows.jsonl` retain the individual predictions and quantities needed to inspect summaries. Image-panel rendering is separate from these numerical experiments.

Useful reference checks: mean natural brain-SSIM addition is 0.120508, the natural harmful fraction at delta = 0.002 is 0.082627, strongest-noise deletion gains about 0.350, and augmentation leaves pooled noise-deletion utility about +0.306. These are reference outputs, not assertions that an unexecuted retraining has reproduced them.

## Compute and testing

On a single RTX 3090, the runs took 3.55 hours for clean training, 6.02 hours for full evaluation, 3.93 hours for augmented training, and 1.49 hours for augmented evaluation. Training's recorded peak allocated GPU memory was about 1.83 GB; memory varies with kernels and inference batch size. The 3,000-step fit took about seven minutes; budget inference took about 29/32 minutes for the short/long models. Preprocessing accumulated 18,363 patient-seconds (about 51 minutes divided across six workers, excluding I/O and scheduling); decomposition took 81 seconds on CPU. The archives total 12.76 GB; retain additional space for extracted NIfTI volumes, aligned volumes, prepared slices, checkpoints, and case outputs.

```bash
python -m pytest experiments/ixi/tests -q
```

The smoke test creates tiny synthetic official-layout NIfTI archives, performs registration and splitting, trains the unchanged architecture for a few CPU steps, evaluates all eight corruption families, and exercises summaries, augmentation, and the budget/SNR path. It checks utility signs, the decomposition identity, patient-disjoint folds, source permutation/absence behavior, metrics, and undefined bootstrap draws. Synthetic values are execution tests and are not paper results.
