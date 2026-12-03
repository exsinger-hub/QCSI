#!/usr/bin/env bash
# Reproduce the SEN12MS-CR study from the repository root.
#
# Preparation is a one-time CPU pass over the official GeoTIFFs (time depends on
# storage).  Each 120,000-update training run takes about 8.2 h on the CUDA GPU
# used for the paper (RTX 4090; 0.246 s/update for the transformer; U-Net is of
# the same order).  Native and zero-fill inference together took roughly 2 min
# for the 7,899-patch official test split; the ROI bootstrap summaries are CPU
# work and take about 4 min for 10,000 draws.
set -euo pipefail

PYTHON=${PYTHON:-python}
UNET_CONFIG=experiments/sar/configs/unet.yaml
TRANSFORMER_CONFIG=experiments/sar/configs/transformer.yaml

# 1. Convert official SEN12MS-CR GeoTIFF triplets to per-ROI arrays.
$PYTHON -m experiments.sar.prepare --config "$UNET_CONFIG" --workers "${PREP_WORKERS:-1}"

run_architecture() {
  local config=$1
  local out=$2
  local step=$3

  # 2. Train the official model and five ROI cross-fitting models.
  $PYTHON -m experiments.sar.train --config "$config" --split official
  for fold in 0 1 2 3 4; do
    $PYTHON -m experiments.sar.train --config "$config" --split "fold${fold}"
  done

  # 3. Run the complete three-subset native lattice on official test and folds.
  $PYTHON -m experiments.sar.evaluate --config "$config" --split official --which test \
    --step "$step" --run "$out/official"
  for fold in 0 1 2 3 4; do
    $PYTHON -m experiments.sar.evaluate --config "$config" --split "fold${fold}" \
      --step "$step" --run "$out/fold${fold}"
  done

  # 4. Measure present-zero versus native absence on every held-out fold.
  for fold in 0 1 2 3 4; do
    $PYTHON -m experiments.sar.evaluate_zerofill --config "$config" --fold "$fold" \
      --step "$step" --run "$out/fold${fold}"
  done

  # 5. Train and evaluate the two fixed-input specialist controls.  Each extra
  #    120k-update specialist is about 8 h on the same CUDA GPU.
  $PYTHON -m experiments.sar.train --config "$config" --split official --subset keep \
    --out "$out/spec_keep"
  $PYTHON -m experiments.sar.train --config "$config" --split official --subset sar \
    --out "$out/spec_sar"
  for which in validation test; do
    $PYTHON -m experiments.sar.evaluate --config "$config" --split official --which "$which" \
      --step "$step" --run "$out/spec_keep/official"
    $PYTHON -m experiments.sar.evaluate --config "$config" --split official --which "$which" \
      --step "$step" --run "$out/spec_sar/official"
  done
  $PYTHON -m experiments.sar.analyze_specialists --config "$config" --step "$step"

  # 6. Turn per-patch outcomes into the published sar_results.json schema,
  #    plus the exploratory zero-fill and explicit 10k-draw E4 summaries.
  $PYTHON -m experiments.sar.analyze --config "$config" --step "$step"
  $PYTHON -m experiments.sar.analyze_zerofill --config "$config" --step "$step"
  if [[ "$config" == "$TRANSFORMER_CONFIG" ]]; then
    $PYTHON -m experiments.sar.e4_bootstrap_10000 --config "$config" --step "$step" \
      --other-config "$UNET_CONFIG" --other-step 97500
  else
    $PYTHON -m experiments.sar.e4_bootstrap_10000 --config "$config" --step "$step"
  fi
}

run_architecture "$UNET_CONFIG" runs/sar/unet 97500
run_architecture "$TRANSFORMER_CONFIG" runs/sar/transformer 112500

# 7. Combine both official-test fidelity runs in the patch-weighted reference schema.
$PYTHON -m experiments.sar.fidelity --config "$TRANSFORMER_CONFIG" --step 112500 \
  --other-config "$UNET_CONFIG" --other-step 97500

