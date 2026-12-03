#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Edit the YAML paths or pass CLI overrides:
# bash experiments/sen12mscrts/run_all.sh --data-root data/sen12mscrts --out outputs/sen12mscrts
# NPROC=1 uses one GPU; NPROC=2 reproduces the published batch decomposition.
CONFIG="${CONFIG:-experiments/sen12mscrts/configs/full.yaml}"
NPROC="${NPROC:-2}"
PYTHON="${PYTHON:-python}"

# Official downloads + SHA-512 + extraction. CPU/network; 697.27 GB of archives.
# Total transfer time was not recorded as a single measurement; allow many hours.
"$PYTHON" -m experiments.sen12mscrts.download --config "$CONFIG" "$@"

# Select dates with s2cloudless, preserve native grids, and pack float32 shards.
# CPU only: one logged 341-patch ROI took 21.9 minutes; full-cohort time is unmeasured.
"$PYTHON" -m experiments.sen12mscrts.prepare --config "$CONFIG" "$@"

# 60,000 steps, effective batch 16. Logged: 10.01 hours on two RTX 3090 24-GB GPUs.
# One GPU uses 16 accumulation passes; its full-run timing has not been measured.
if [[ "$NPROC" == "1" ]]; then
    "$PYTHON" -m experiments.sen12mscrts.train --config "$CONFIG" "$@"
else
    "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
        --module experiments.sen12mscrts.train --config "$CONFIG" "$@"
fi

# All validation cases, all 15 subsets, and three optical zero-fills.
# Logged: 12.0 minutes on one RTX 3090, batch 1.
"$PYTHON" -m experiments.sen12mscrts.evaluate --config "$CONFIG" --split val "$@"

# All test cases, same selected checkpoint and interventions.
# Logged: 29.6 minutes on one RTX 3090, batch 1.
"$PYTHON" -m experiments.sen12mscrts.evaluate --config "$CONFIG" --split test "$@"

# Six endpoint groups, patch fidelity, ROI CSV, and cross-testbed row.
# CPU only, 10,000 ROI bootstrap draws; isolated analysis timing was not logged.
"$PYTHON" -m experiments.sen12mscrts.analyze --config "$CONFIG" "$@"
