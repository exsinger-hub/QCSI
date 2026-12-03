"""Build the CodeBrain training set from the prepared BraTS slices.

Reads the slice layout written by ``experiments/prepare_brats_slices.py`` and writes the arrays the
CodeBrain training scripts expect::

    <out>/train_npy/<patient>-slice_<zzz>.npy   float32, shape (4, 256, 256), channels [t2f, t1n, t2w, t1c]
    <out>/val_npy/...
    <out>/train.txt, <out>/val.txt

The slices are exactly the 5,052 training (77 patients) and 647 validation (10 patients) slices listed in
``train.txt`` and ``val.txt`` next to this file; these patients are disjoint from the 224 evaluation patients.
Each channel goes through the border-16 transform used at evaluation time: with b the median of the
16-pixel image border, x -> clip((x - b) / (1 - b), 0, 1).

Usage::

    python experiments/codebrain/training/build_dataset.py --slices data/brats2023_slices --out data/codebrain_brats
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHANNELS = ("t2f", "t1n", "t2w", "t1c")  # CodeBrain order [flair, t1, t2, t1ce]
NAME = re.compile(r"(BraTS-(?:MEN|MET)-\d{5}-\d{3})-slice_(\d{3})\.npy$")


def border16(x: np.ndarray, border: int = 16, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    edge = np.concatenate([x[:border].ravel(), x[-border:].ravel(),
                           x[border:-border, :border].ravel(), x[border:-border, -border:].ravel()])
    b = float(np.median(edge))
    if 1.0 - b <= eps:
        return np.zeros_like(x)
    return np.clip((x - b) / (1.0 - b), 0.0, 1.0).astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slices", type=Path, required=True, help="data_root written by prepare_brats_slices.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    for split in ("train", "val"):
        names = (HERE / f"{split}.txt").read_text().split()
        folder = args.out / f"{split}_npy"
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            patient, z = NAME.match(name).groups()
            stack = [border16(np.load(args.slices / m / "train" / f"{patient}_{m}_slice_{z}.npy")) for m in CHANNELS]
            np.save(folder / name, np.stack(stack, axis=0))
        (args.out / f"{split}.txt").write_text("".join(f"{split}_npy/{n}\n" for n in names))
        print(f"{split}: {len(names)} slices")
    (args.out / "test.txt").write_text("")


if __name__ == "__main__":
    main()
