# SEN12MS-CR: SAR–optical interventions

This folder reproduces the **SAR U-Net** and **SAR transformer** testbeds (Sec. 4) and the natural-cloud results
(Sec. 5). Both generators reconstruct a clear 13-band optical image from a 2-band SAR image and a cloudy 13-band
optical image:

| Generator | Fusion | Parameters | Selected step |
|:--|:--|--:|--:|
| `SetFuseUNet` | masked mean/max fusion of per-source encoders | 16,787,021 | 97,500 |
| `SourceTokenTransformer` | native source tokens, windowed attention | 14,119,809 | 112,500 |

With two source roles the full nonempty lattice is keep-all, SAR only (delete the optical image) and optical only
(delete SAR). We report the signed deletion effects directly: U = Q(S∖i) − Q(S), positive when deletion helps. LSO
needs K ≥ 3 and is not defined here. The cloudy optical role is known by construction, so SAR only acts as the
label-informed deletion control. Held-out outcomes come from five season-stratified ROI folds; the official
155/10/10 ROI split is used for fidelity and checkpoint selection.

## Data

Download the official SEN12MS-CR release (12 tarballs) from [mediaTUM record 1554803](https://mediatum.ub.tum.de/1554803)
(Ebel et al., 2021) and extract it so that `data_root/normalized/` holds:

```text
normalized/
  s1/ROIs*_<season>_*_p*.tif
  s2_cloudy/ROIs*_<season>_*_p*.tif
  s2_cloudfree/ROIs*_<season>_*_p*.tif
```

The full release has 175 ROIs and 122,218 triplets of 256×256 GeoTIFFs. `prepare.py` clips SAR VV/VH to
[−25, 0] and [−32.5, 0] dB, clips optical reflectance to [0, 10000], and writes one folder per ROI:
`data_root/proc/<season>_<scene>/{sar,cloudy,target,cloud}.npy`, plus `patches.txt`.

```bash
pip install -e ".[experiments]"
python -m experiments.sar.prepare --config experiments/sar/configs/unet.yaml --workers 8
```

All paths come from `configs/unet.yaml` and `configs/transformer.yaml` (relative to the repository root).
`--data-root`, `--out` and `--device cpu` override them without editing the YAML.

## Run everything

```bash
bash experiments/sar/run_all.sh
```

This runs both generators end to end. The individual steps, shown for the U-Net (use `transformer.yaml` and step
112,500 for the transformer), are:

```bash
# 1. official model + five cross-fitted models
python -m experiments.sar.train --config experiments/sar/configs/unet.yaml --split official
for f in 0 1 2 3 4; do python -m experiments.sar.train --config experiments/sar/configs/unet.yaml --split fold$f; done

# 2. the three-subset lattice on the official test split and on each held-out fold
python -m experiments.sar.evaluate --config experiments/sar/configs/unet.yaml \
    --split official --which test --step 97500 --run runs/sar/unet/official
for f in 0 1 2 3 4; do
  python -m experiments.sar.evaluate --config experiments/sar/configs/unet.yaml \
      --split fold$f --step 97500 --run runs/sar/unet/fold$f
  python -m experiments.sar.evaluate_zerofill --config experiments/sar/configs/unet.yaml \
      --fold $f --step 97500 --run runs/sar/unet/fold$f
done

# 3. fixed-input specialists (always keep both / always SAR only), see run_all.sh for their evaluation
python -m experiments.sar.train --config experiments/sar/configs/unet.yaml --split official --subset keep --out runs/sar/unet/spec_keep
python -m experiments.sar.train --config experiments/sar/configs/unet.yaml --split official --subset sar  --out runs/sar/unet/spec_sar
python -m experiments.sar.analyze_specialists --config experiments/sar/configs/unet.yaml --step 97500

# 4. summaries
python -m experiments.sar.analyze            --config experiments/sar/configs/unet.yaml --step 97500
python -m experiments.sar.analyze_zerofill   --config experiments/sar/configs/unet.yaml --step 97500
python -m experiments.sar.e4_bootstrap_10000 --config experiments/sar/configs/unet.yaml --step 97500
python -m experiments.sar.fidelity --config experiments/sar/configs/transformer.yaml --step 112500 \
    --other-config experiments/sar/configs/unet.yaml --other-step 97500
```

`evaluate.py` writes paired per-patch outcomes and relational evidence for keep-all, SAR only and optical only.
`evaluate_zerofill.py` keeps both inputs present and replaces one with zeros, the zero-fill control. Intervention
means average patches within an ROI and bootstrap whole ROIs (10,000 draws, seed 2027). The cloud-detection AUROC
inside `sar_results.json` uses 2,000 draws; `e4_bootstrap_10000.py` gives the same comparison with 10,000 draws.

## Outputs

Summaries go to `runs/sar/<generator>/results/` and can be compared with the released files in `results/sar/`:

| Step | Output | Paper | Released reference |
|:--|:--|:--|:--|
| `evaluate` + `analyze` | `sar_results.json` | SAR figure and table (Sec. 4–5) | `sar/unet/sar_results.json`, `sar/transformer/sar_results.json` |
| `evaluate_zerofill` + `analyze_zerofill` | `sar_zerofill.json` / `zerofill.json` | Supplement, zero-fill control | `sar/unet/sar_zerofill.json`, `sar/transformer/zerofill.json` |
| `analyze_specialists` | `sar_specialists.json` | Supplement, fixed-input specialists | `sar/unet/sar_specialists.json` |
| `e4_bootstrap_10000` | `e4_bootstrap_10000.json` | cloud detection vs. removal | `sar/transformer/e4_bootstrap_10000.json`, `review_checks/e4_cloud_orientation.json` |
| `fidelity` | `fidelity_patch_bootstrap.json` | Supplement, fidelity intervals | `sar/fidelity_patch_bootstrap.json` |

## Compute

One 120,000-update training run takes about 8.2 h on an RTX 4090 (0.246 s per transformer update; the U-Net is
similar), with 1.8 GiB peak memory at batch size 8. Each generator needs eight runs (official, five folds, and the
two specialists trained on the official split). Evaluating the 7,899 official-test patches takes about two
minutes; the bootstrap summaries take about four minutes on CPU.

## Tests

```bash
pytest experiments/sar/tests
```

The smoke test builds five tiny synthetic ROIs, then trains and evaluates both generators on CPU and checks the
summary keys.
