"""Convert BraTS 2023 MEN/MET NIfTI volumes into the 2-D slice layout used by the MRI testbeds.

This is the exact preprocessing behind every BraTS number in the paper (MRI-A and CodeBrain):

* axial slices z = 37, ..., 116 (the middle 80 of the 155 slices of the 240 x 240 x 155 volume);
* each slice is zero-padded by 8 pixels on every side to 256 x 256;
* per-slice intensity normalization in float32:
    - t1c:       clip(x / P99.5(x), 0, 1)
    - t1n, t2f:  clip(x / P99(x), 0, 1)
    - t2w:       sigmoid((x - mean(x[x > 0])) / std(x[x > 0]))
  where the percentile is taken over all 256 x 256 pixels of the padded slice;
* segmentation slices are stored unchanged as uint8.

Output layout (the ``data_root`` expected by ``experiments/mria`` and ``experiments/codebrain``)::

    <out>/{t1n,t1c,t2w,t2f,seg}/train/<patient>_<modality>_slice_<zzz>.npy

Every patient is written to ``train/``; which patients are used for training, validation and evaluation is
decided by the patient lists in each experiment's ``configs/`` directory.

Usage::

    python experiments/prepare_brats_slices.py \
        --raw /data/BraTS2023/BraTS-MEN-Train /data/BraTS2023/BraTS-MET-Train \
        --out /data/brats2023_slices --workers 16
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODALITIES = ("t1n", "t1c", "t2w", "t2f", "seg")
FIRST_SLICE, NUM_SLICES, PAD = 37, 80, 8
PERCENTILE = {"t1c": 99.5, "t1n": 99.0, "t2f": 99.0}
PATIENT = re.compile(r"(BraTS-(?:MEN|MET)-\d{5}-\d{3})-(t1n|t1c|t2w|t2f|seg)\.nii(?:\.gz)?$")


def normalize(x: np.ndarray, modality: str) -> np.ndarray:
    """Per-slice normalization of a padded float32 slice."""
    x = x.astype(np.float32)
    if modality == "t2w":
        fg = x[x > 0]
        if fg.size == 0:
            return np.full_like(x, 0.5)
        mu, sd = fg.mean(), fg.std()
        return (1 / (1 + np.exp(-(x - mu) / sd))).astype(np.float32)
    p = np.percentile(x, PERCENTILE[modality])
    if p <= 0:
        return np.zeros_like(x)
    return np.clip(x / p, 0, 1).astype(np.float32)


def find_volumes(roots: list[Path]) -> dict[str, dict[str, Path]]:
    """Map patient id -> modality -> NIfTI path; works for per-patient and per-modality folder layouts."""
    found: dict[str, dict[str, Path]] = {}
    for root in roots:
        for path in root.rglob("*.nii*"):
            m = PATIENT.search(path.name)
            if m:
                found.setdefault(m.group(1), {})[m.group(2)] = path
    return {pid: mods for pid, mods in sorted(found.items()) if all(k in mods for k in MODALITIES)}


def convert_patient(args: tuple[str, dict[str, Path], Path, bool]) -> str:
    import nibabel as nib

    pid, paths, out, overwrite = args
    for modality in MODALITIES:
        folder = out / modality / "train"
        folder.mkdir(parents=True, exist_ok=True)
        volume = None
        for z in range(FIRST_SLICE, FIRST_SLICE + NUM_SLICES):
            target = folder / f"{pid}_{modality}_slice_{z:03d}.npy"
            if target.exists() and not overwrite:
                continue
            if volume is None:
                volume = nib.load(str(paths[modality])).get_fdata()
                if volume.shape != (240, 240, 155):
                    raise ValueError(f"{paths[modality]}: expected 240x240x155, got {volume.shape}")
            if modality == "seg":
                arr = np.pad(volume[:, :, z].astype(np.uint8), PAD)
            else:
                arr = normalize(np.pad(volume[:, :, z].astype(np.float32), PAD), modality)
            np.save(target, arr)
    return pid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", nargs="+", type=Path, required=True,
                        help="folders containing the official BraTS 2023 MEN and/or MET training data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patients", type=Path, default=None,
                        help="optional text file with one patient id per line (default: all complete patients)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    volumes = find_volumes(args.raw)
    if args.patients is not None:
        wanted = [line.strip() for line in args.patients.read_text().splitlines() if line.strip()]
        missing = [p for p in wanted if p not in volumes]
        if missing:
            raise SystemExit(f"{len(missing)} requested patients not found, e.g. {missing[:3]}")
        volumes = {p: volumes[p] for p in wanted}
    print(f"converting {len(volumes)} patients -> {args.out}")
    jobs = [(pid, mods, args.out, args.overwrite) for pid, mods in volumes.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(convert_patient, jobs, chunksize=4), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")


if __name__ == "__main__":
    main()
