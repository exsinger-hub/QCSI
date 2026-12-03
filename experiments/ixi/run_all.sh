#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root after placing the three official archives in
# data/ixi/downloads/. Edit the YAML paths before starting with another location.
original=experiments/ixi/configs/paper.yaml
augmented=experiments/ixi/configs/augmentation.yaml
short=experiments/ixi/configs/short.yaml
budget=experiments/ixi/configs/budget.yaml

# Inventory/extract and hospital-stratified split: CPU, disk-speed dependent.
python -m experiments.ixi.split --config "$original"
# Rigid alignment and masks: CPU, about 51 minutes at six workers, estimated
# from 18,363 accumulated patient-seconds in the original preprocessing log.
python -m experiments.ixi.preprocess --config "$original"
# Clean training: one RTX 3090, about 3.55 h; best step 74,000 of 84,000.
python -m experiments.ixi.train --config "$original"
# Natural and synthetic interventions: one RTX 3090, about 6.02 h in the log.
python -m experiments.ixi.evaluate --config "$original"
# Detection, benefit prediction, and site comparisons: CPU; elapsed time was
# not recorded for the complete original summary step.
python -m experiments.ixi.analyze --config "$original"
# Harm/information decomposition: CPU, about 81 s in the original log.
python -m experiments.ixi.decompose --config "$original"

# Augmented training: one RTX 3090, about 3.93 h; best step 95,000.
python -m experiments.ixi.train --config "$augmented"
# Same intervention grid under the augmented model: about 1.49 h in the log.
python -m experiments.ixi.evaluate --config "$augmented"
# Exactly paired patient comparison: CPU; no reliable elapsed-time log.
python -m experiments.ixi.compare_augmentation --config "$augmented"

# Independent clean 3,000-step endpoint: one RTX 3090, about seven minutes.
python -m experiments.ixi.train --config "$short"
# Shared amplitude/SNR grid, bias, ghosting, and CUDA timing: one RTX 3090,
# about 29 minutes at 3,000 steps and 32 minutes at 74,000 steps.
python -m experiments.ixi.budget --config "$budget" --endpoint 3000
python -m experiments.ixi.analyze_budget --config "$budget" --endpoint 3000
python -m experiments.ixi.budget --config "$budget" --endpoint 74000
# Also writes the paired 74,000-minus-3,000 summary once both files exist.
python -m experiments.ixi.analyze_budget --config "$budget" --endpoint 74000
