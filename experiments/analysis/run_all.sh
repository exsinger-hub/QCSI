#!/usr/bin/env bash
# Run from the repository root; every step runs on CPU.
# The main policy table (Table 4) comes from build_arrays + reproduce.lso_policies (about a minute);
# the full policies step with all controls takes about 40 minutes for CodeBrain and several hours for MRI-A.
set -euo pipefail
CONFIG="${1:-experiments/analysis/configs/default.yaml}"

DATA=$(python -c 'import sys,yaml; c=yaml.safe_load(open(sys.argv[1])); print(c.get("data_root","."))' "$CONFIG")
MRIA=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["inputs"]["mria"])' "$CONFIG")
CB=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["inputs"]["codebrain"])' "$CONFIG")
OUT=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["out"])' "$CONFIG")
python -m experiments.analysis.build_arrays --input "$DATA/$MRIA" --out "$OUT/arrays/mria_arrays.npz"
python -m experiments.analysis.build_arrays --input "$DATA/$CB" --out "$OUT/arrays/codebrain_arrays.npz"
python -m reproduce.lso_policies --data "$OUT/arrays" --out "$OUT/policy/lso_policies.json"

python -m experiments.analysis.evidence --config "$CONFIG" --model both
python -m experiments.analysis.decomposition --config "$CONFIG" --model both
python -m experiments.analysis.lso --config "$CONFIG" --model both
python -m experiments.analysis.policies --config "$CONFIG" --model both
python -m experiments.analysis.baselines --config "$CONFIG" --model both
python -m experiments.analysis.calibration --config "$CONFIG" --model both
python -m experiments.analysis.diagnostics --config "$CONFIG" --model both
python -m experiments.analysis.cross_testbed --config "$CONFIG"

