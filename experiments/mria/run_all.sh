#!/usr/bin/env bash
# Run from the repository root. Edit paths in the YAML before starting.
set -euo pipefail
CONFIG="${1:-experiments/mria/configs/paper.yaml}"
run() { local step="$1"; shift; python -m "experiments.mria.${step}" --config "$CONFIG" "$@"; }
OUT=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["out"])' "$CONFIG")
SEEDS=$(python -c 'import sys,yaml; print(*yaml.safe_load(open(sys.argv[1]))["seeds"])' "$CONFIG")
ORIGINAL_STEPS=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["train"]["original_steps"])' "$CONFIG")

# NIfTI -> 256 x 256 normalized slices for the 866 listed patients (CPU, skips existing files).
run prepare

# Patient manifests and the six-family grid, CPU; runtime depends on storage.
# The old implementation that also saved all corrupted arrays took 443 s on CPU.
run data
run cases

for seed in $SEEDS; do
  # Clean J0: 761.8 s for seed 21 in the archived training log, 5.25 GiB peak.
  # That log identifies CUDA but does not identify the GPU model.
  run train --seed "$seed"

  # Keep-all, deletion, repair counterfactuals, and clean addition: no separate timing archived.
  run intervene --seed "$seed"

  # Full lattice: archived 224-patient run took 6.40 h for all 3 seeds on RTX 4090.
  run lattice --seed "$seed"
  run replacement --seed "$seed"

  # LSO: archived seed 21 took 1.95 h; its stage log lacks the GPU model.
  # This release also recomputes target outcomes, which the old run read from the lattice.
  run lso_forwards --seed "$seed"
  run lso_forwards --seed "$seed" --clean

  # Four-metric checkpoint controls and wider noise/SNR sweep; no separate time archived.
  run checkpoint_eval --seed "$seed"
  run checkpoint_eval --seed "$seed" --noise-sweep
  run summarize --seed "$seed" --kind families
  run summarize --seed "$seed" --kind noise

  # Batch-one RTX 3090 reference: 6.4 ms keep-all versus 46.9 ms LSO device forwards.
  # Five warmups, ten repetitions, first sixteen patients; CPU overhead measured separately.
  run latency --seed "$seed"
  run summarize --seed "$seed" --kind latency

  # Continue the original optimizer/data/RNG stream through 74k and validation stopping.
  # No complete continuation wall-time log was supplied; budget up to 100k total steps.
  run train --seed "$seed" --continue-training \
    --resume "$OUT/checkpoints/seed_${seed}/step_${ORIGINAL_STEPS}.pth"
  for endpoint in fixed secondary; do
    run checkpoint_eval --seed "$seed" --endpoint "$endpoint"
    run checkpoint_eval --seed "$seed" --endpoint "$endpoint" --noise-sweep
    run summarize --seed "$seed" --endpoint "$endpoint" --kind families
    run summarize --seed "$seed" --endpoint "$endpoint" --kind noise
    run latency --seed "$seed" --endpoint "$endpoint"
    run summarize --seed "$seed" --endpoint "$endpoint" --kind latency
  done

  # The selected-checkpoint LSO and clean mixture inputs used in the supplement.
  run lso_forwards --seed "$seed" --endpoint secondary
  run lso_forwards --seed "$seed" --endpoint secondary --clean
done
# Learned policies, nested thresholds, AUROCs and paper bootstrap tables are in experiments/analysis.
