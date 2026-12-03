#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Edit the YAML paths or append CLI overrides.
CONFIG="${1:-experiments/codebrain/configs/full.yaml}"
if [[ $# -gt 0 ]]; then shift; fi
PYTHON="${PYTHON:-python}"

# Prerequisites: obtain BraTS 2023 and its original prepared slice files,
# install the external CodeBrain implementation, and obtain the frozen checkpoint.
# The study uses a frozen third-party generator; there is no generator training step.

# CPU: inspect masks and generate the exact eight-case panels. Time depends on disk I/O;
# a separate historical timing for this panel-only step was not retained.
"$PYTHON" -m experiments.codebrain.prepare --config "$CONFIG" "$@"

# Clean-training calibration: historically 264 s (4.4 min), RTX 4090, FP32, batch one.
"$PYTHON" -m experiments.codebrain.calibrate --config "$CONFIG" "$@"

# Keep/delete/zero/lattice: comparable historical full lattice run 73 min, RTX 4090.
# The separate earlier keep/delete sweep took 87 min; this script combines the work.
"$PYTHON" -m experiments.codebrain.intervene --config "$CONFIG" "$@"

# LSO: position 0 about 108 min; position 1 about 127 min; clean scores about 7.4 min
# in the historical runs, RTX 4090, FP32, batch one. This release also writes residuals.
"$PYTHON" -m experiments.codebrain.lso_forwards --config "$CONFIG" "$@"

# CPU: paired endpoint and position-0 H/V/U JSON summaries; normally seconds to minutes.
# A historical full decomposition analysis took 13 s; it included additional statistics.
"$PYTHON" -m experiments.codebrain.summarize --config "$CONFIG" "$@"
