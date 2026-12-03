#!/usr/bin/env bash
# Train the CodeBrain generator used as the second MRI testbed (two GPUs, about 3 h on 2x RTX 4090).
#
#   bash experiments/codebrain/training/train.sh /path/to/CodeBrain /path/to/codebrain_brats /path/to/codebrain_models
#
# 1) clones the official CodeBrain code at the commit we used and applies codebrain_lso.patch
#    (TensorBoard optional, spatial augmentation disabled);
# 2) stage 1, reconstructor: batch 6 per GPU, 24 epochs = 10,104 updates;
# 3) stage 2, grader (target hidden): batch 16 per GPU, 64 epochs = 10,112 updates.
# The checkpoint used in the paper is stage 2's <grad_name>_BRATS_best.pth.
set -euo pipefail
CB=${1:?CodeBrain checkout directory}
DATA=${2:?output of build_dataset.py}
MODELS=${3:?model directory}
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

if [[ ! -d "$CB/.git" ]]; then
  git clone https://github.com/ycwu1997/CodeBrain.git "$CB"
  git -C "$CB" checkout c5d08bf6b2d15b12910d9a2f403d3d1524be4851
  git -C "$CB" apply "$HERE/codebrain_lso.patch"
fi
mkdir -p "$MODELS"
CFG="$CB/CodeBrain/code/configs/params_brats_lso.yaml"
sed -e "s#/path/to/codebrain_brats/#${DATA%/}/#" -e "s#/path/to/codebrain_models/#${MODELS%/}/#" \
    "$HERE/params_brats_lso.yaml" > "$CFG"
cd "$CB/CodeBrain/code"

torchrun --nproc_per_node 2 --master_port 12487 train_rec.py \
  --config "$CFG" --rec_name cb_rec_lso --total_iterations 10104 --bs 6
REC=$(ls -d "$MODELS"/cb_rec_lso_BRATS_* | tail -1)

torchrun --nproc_per_node 2 --master_port 12488 train_grad.py \
  --config "$CFG" --grad_name cb_grad_lso --rec_path "$REC" --rec_name cb_rec_lso \
  --total_iterations 10112 --bs 16
GRAD=$(ls -d "$MODELS"/cb_grad_lso_BRATS_* | tail -1)
echo "checkpoint: $GRAD/cb_grad_lso_BRATS_best.pth"
