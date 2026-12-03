# SEN12MS-CR-TS

This testbed reconstructs a separate clear 13-band optical target from one SAR acquisition and three optical dates with natural clouds. Its flexible-subset U-Net accepts all 15 nonempty source subsets, using 9/5/13 training/validation/test ROIs. It implements the natural multi-temporal cloud experiment in the paper's **Intervention Protocol**, **Natural clouds: recognized is not removable**, and supplementary **Natural multi-temporal clouds** sections (Sec. 4, Sec. 5.6, Supplement S6).

The implementation is self-contained and does not import the shared `lso` package.

## Install and configure

Use Python 3.10 or newer. Full distributed training uses Linux with a CUDA-enabled PyTorch build and NCCL; the synthetic CPU suite also runs on Windows. Install the dependencies from the repository root:

```bash
python -m pip install -r experiments/sen12mscrts/requirements.txt
python -m pytest experiments/sen12mscrts/tests -q
```

Dependencies are PyTorch, NumPy, SciPy, PyYAML, scikit-learn, rasterio/affine, s2cloudless, LightGBM, and pytest. s2cloudless and LightGBM are pinned to the versions used for case construction. The original run used PyTorch 2.1.2 with CUDA 11.8, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.6.1, and rasterio 1.4.3. Hardware and library versions can affect training reproducibility.

Edit [configs/full.yaml](configs/full.yaml). All relative paths are resolved from the current working directory, so run commands from the repository root. `data_root` contains `raw/`, `archives/`, and `prepared/`; `out` contains checkpoints, evaluation arrays, and summaries. Each entry point accepts `--data-root`, `--out`, `--device`, and `--set dotted.key=value`. For example, `--set train.workers=0` disables training loader workers. `paths.checkpoint`, `paths.validation_arrays`, and `paths.test_arrays` default to files under `out` and can be overridden independently.

## Dataset

Use **SEN12MS-CR-TS (Ebel et al., 2022)**, the 30-date GeoTIFF release. Official sources are [training/validation, mediaTUM 1639953](https://mediatum.ub.tum.de/1639953) and [test, mediaTUM 1659251](https://mediatum.ub.tum.de/1659251). The [dataset repository](https://github.com/PatrickTUM/SEN12MS-CR-TS) documents the data. Split membership follows the [UnCRtainTS loader at commit `5e1f1b58e993645e765b64e10b6e9c7ff828b36f`](https://github.com/PatrickTUM/UnCRtainTS/blob/5e1f1b58e993645e765b64e10b6e9c7ff828b36f/data/dataLoader.py); no third-party loader implementation is bundled.

[splits.json](splits.json) includes the official 35/5/13 memberships and the effective 9/5/13 selection. Training takes the first two official training ROI paths alphabetically per continent, excluding `ROIs1868/114` because all 289 SAR date-0 patches lack georeferencing. Validation and test membership and order are unchanged. The expected eligible patch counts are **2,478 train, 1,405 validation, and 3,431 test**; checkpoint selection uses 1,249 validation patches after the 256-per-ROI cap.

The bundled [training checksum list](checksums/official_train_checksums.sha512) and [test checksum list](checksums/official_test_checksums.sha512) are the original official SHA-512 lists, copied unchanged. They identify ten regional/sensor archives per split, including `s1_africa.tar.gz` and `s1_africa_test.tar.gz`. Downloading all required archives transfers 697,270,216,267 bytes (about 697 GB). Prepared float32 arrays alone occupy about 104 GB, in addition to extracted TIFFs and archives; use a disk with ample free space.

```bash
python -m experiments.sen12mscrts.download --config experiments/sen12mscrts/configs/full.yaml
```

For archives obtained directly from the official site, place them in `<data_root>/archives/` and add `--offline`. The command always checks the official SHA-512 before extraction. It retains the selected ROIs, all 30 optical dates, and SAR date 0. Partial HTTP downloads can continue on rerun; checksum failures stop execution. Download URLs are configurable if the official service changes.

The expected extracted layout is:

```text
<data_root>/
  archives/
    s1_africa.tar.gz
    s2_africa.tar.gz
    ...
    s2_europa_test.tar.gz
  raw/
    ROIs1868/
      121/
        S1/0/<original_prefix>_YYYY-MM-DD_patch_0.tif
        S2/0/<original_prefix>_YYYY-MM-DD_patch_0.tif
        S2/1/<original_prefix>_YYYY-MM-DD_patch_0.tif
        ...
        S2/29/<original_prefix>_YYYY-MM-DD_patch_0.tif
    ...
```

Each SAR TIFF has shape `(2, 256, 256)` and each optical TIFF `(13, 256, 256)`. Filenames must retain their dates and numeric patch IDs. Train/validation and test archives are merged into this common ROI tree without renaming ROI identities.

## Run

1. **Prepare the cases and shards.**

   ```bash
   python -m experiments.sen12mscrts.prepare --config experiments/sen12mscrts/configs/full.yaml
   ```

   s2cloudless uses threshold 0.4, all 13 bands, averaging radius 4, and dilation radius 2. The target is the least-covered of 30 dates, with lower date index breaking ties; coverage must be at most 0.001. Inputs are the earliest three non-target dates with coverage greater than 0.001, filled from the earliest remaining dates if necessary. SAR always comes from date 0. Each ROI's `manifest.json` records dates, cloud fractions, and exclusions. An ROI with no eligible patch stops preparation.

   Optical grids must be identical. SAR and optical CRS/shapes must agree, with every optical center less than half a SAR pixel from the identically indexed SAR center; no resampling is performed. SAR uses VV `[-25,0]` and VH `[-32.5,0]` scaling, including the original float16 storage round-trip. Optical values are clipped to `[0,10000]`, truncated to int16, and divided by 10000 when packed into float32 shards.

2. **Train with the published two-GPU batch decomposition.**

   ```bash
   torchrun --standalone --nproc_per_node=2 --module experiments.sen12mscrts.train --config experiments/sen12mscrts/configs/full.yaml
   ```

   A single GPU is also supported:

   ```bash
   python -m experiments.sen12mscrts.train --config experiments/sen12mscrts/configs/full.yaml
   ```

   The 16,787,021-parameter model uses widths `[64,128,256,512]`, two residual encoder blocks per scale, modality-specific stems, shared optical encoding, masked mean/max fusion, and count-conditioned FiLM. Each sample draws keep-all with probability 0.5, and each other nonempty subset with probability `0.5/14`. Training uses seed 2027, paired rotations/flips, `L1 + 0.5*(1-SSIM)`, AdamW (`lr=0.0002`, betas `0.9/0.99`, weight decay `0.0001`), gradient norm clip 1, 1,000-step warmup, and cosine decay through 60,000 optimizer steps.

   BF16 convolutions use FP32 losses. Effective batch remains 16: two GPUs use microbatch 1 with eight accumulation passes; one GPU uses sixteen passes. Changing world size changes the rank/worker sample streams and floating-point reduction order, so single-GPU training is not a bitwise replay of the two-GPU run. Use two GPUs, four loader workers per rank, and the default microbatch for the published recipe.

   Validation runs every 3,000 steps on the SHA-256-ordered cap of 256 patches per ROI. Maximum ROI-macro keep-all SSIM selects `best.pt`; exact ties retain the earlier checkpoint. The published run selected step **39,000**. `latest.pt` includes optimizer, scheduler, and RNG states, but this entry point starts fresh and refuses to overwrite a checkpoint. Loader positions were not saved in the original checkpoints, so exact continuation is not offered.

3. **Evaluate all subsets and zero-fill controls.**

   ```bash
   python -m experiments.sen12mscrts.evaluate --config experiments/sen12mscrts/configs/full.yaml --split val
   python -m experiments.sen12mscrts.evaluate --config experiments/sen12mscrts/configs/full.yaml --split test
   ```

   `--checkpoint path/to/best.pt` loads an existing checkpoint without changing its state-dictionary keys. Evaluation uses every eligible validation/test patch with batch size 1. Bit codes 1–15 encode `[SAR,opt1,opt2,opt3]`; keep-all is 15 and single deletions are `[14,13,11,7]`. `eval_<split>.npz` stores `(N,15)` SSIM/PSNR/SAM/MAE/RMSE arrays, `(N,3)` optical zero-fill arrays, `(N,4)` singleton-reconstruction relation scores, the zero-image SSIM anchor, and case/ROI/date/cloud metadata.

4. **Summarize the per-case arrays.**

   ```bash
   python -m experiments.sen12mscrts.analyze --config experiments/sen12mscrts/configs/full.yaml
   ```

   For previously computed arrays, use `--validation-arrays path/to/eval_val.npz --test-arrays path/to/eval_test.npz`. Outputs are `N1_results.json`, `patch_fidelity.json`, `per_roi_endpoints.csv`, and `cross_testbed_row.json` under `out`.

   Signed utility is `U_i = SSIM(delete i) - SSIM(keep-all)`; positive means deletion helps, with indifference margin `delta=0.002`. These observed dates do not provide paired clean replacements for the same acquisition, so this testbed does not separately estimate harm `H_i` or clean information value `V_i`. It also does not manufacture a label-informed deletion or clean-source addition policy from the cloud strata. The six endpoint groups cover observed source utility, full-lattice oracles, negative quality Shapley contributions, input-only benefit prediction, and zero-fill controls. The empty Shapley anchor is SSIM of a zero image against the target, not a model prediction for an empty subset.

   Effects average eligible patch/source units within ROI before equal ROI weighting. Confidence intervals use 10,000 whole-ROI multinomial draws, seed 2027; fewer than three contributing ROIs yield no interval. Benefit AUROC pools optical source units, with ROI-cluster bootstrap and validation-only, ROI-balanced logistic fits. Patch fidelity instead bootstraps ROI sums and counts to retain patch weighting. The separate restricted optical-date LSO estimate described later in the supplement is outside these four reference outputs; the cross-testbed row here supplies combined benefit and single-deletion oracle markers only.

Run the complete sequence with `bash experiments/sen12mscrts/run_all.sh`; use `NPROC=1` for one GPU. The script accepts common CLI overrides and lists every step.

## Compute and expected outputs

The original run took **36,049.7 seconds (10.01 hours)** on two RTX 3090 24-GB GPUs. Full lattice evaluation took **722.4 seconds (12.0 minutes)** for validation and **1,778.0 seconds (29.6 minutes)** for test on one RTX 3090. CPU preparation of one 341-patch ROI took **1,314.9 seconds (21.9 minutes)**; a consolidated download/preparation runtime and an isolated analysis runtime were not logged. These measurements come from the original run logs; the training and evaluation metadata are also represented in the frozen result bundle.

Expected reference values include ROI-macro keep-all SSIM about **0.857**, PSNR **27.38 dB**, and SAM **11.31 degrees**; patch-weighted SSIM is **0.852548**. Combined benefit AUROC is **0.604904**, and the single-deletion oracle gain is **0.0118034 SSIM**. Cloudy-source deletion averages **-0.0024** with a clearer optical peer and **-0.0109** without one; these peer strata are observational.

All reference paths below are relative to the repository root. Scientific endpoint keys and counts retain the reference schemas. Output-file references point to the newly generated files.

| Step | Output file | Paper table/figure or section | Reference file in `results/` |
| --- | --- | --- | --- |
| Prepare | `prepared/<ROI>/manifest.json`, `packed.json`, `packed/*.npy` | Intervention Protocol; Supplement S6 | `results/sen12mscrts/runs/full/config.json` (effective cohort) |
| Train | `best.pt`, `latest.pt`, `history.json`, `validation_manifest.json` | Supplement S6, generator/evaluation | `results/sen12mscrts/runs/full/history.json`, `results/sen12mscrts/validation_curve.csv` |
| Evaluate + analyze | `eval_val.npz`, `eval_test.npz`, `N1_results.json` | Table S15; natural-cloud paragraph | `results/sen12mscrts/results/N1_results.json` |
| Analyze patch fidelity | `patch_fidelity.json` | Fidelity context; supplementary summary uses ROI means | `results/sen12mscrts/patch_fidelity.json` |
| Analyze ROI effects | `per_roi_endpoints.csv` | Table S15, cloud/peer strata | `results/sen12mscrts/per_roi_endpoints.csv` |
| Analyze cross-testbed row | `cross_testbed_row.json` | Fig. 7, benefit/oracle markers | `results/sen12mscrts/cross_testbed_row.json` |

Training from the official TIFFs produces the weights and the full evaluation arrays. The smoke test runs the whole pipeline on tiny synthetic TIFFs with a small model on CPU.
