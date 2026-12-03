"""Prepare official SEN12MS-CR GeoTIFFs into the processed ROI layout.

Expected input (the mediaTUM release after extraction)::

    <source_root>/{s1,s2_cloudy,s2_cloudfree}/ROIs<id>_<season>_<scene>_p<patch>.tif

The resulting arrays are byte-compatible in shape, dtype, clipping, and cloud
metadata with the original preparation script.  ``--allow-small`` is useful for
local smoke fixtures; a real release is checked for 175 ROIs and 122,218
triplets by default.
"""

from __future__ import annotations

import argparse
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from .data import clip_opt, cloud_score, compute_cloud_metadata, load_config, norm_sar

PATTERN = re.compile(r"ROIs\d+_(spring|summer|fall|winter)_(\d+)_p(\d+)\.tif$")


def index(source_root: str | Path) -> dict[str, list[tuple[int, str]]]:
    source_root = Path(source_root)
    rois: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for file in sorted((source_root / "s1").iterdir()):
        match = PATTERN.match(file.name)
        if match:
            rois[f"{match.group(1)}_{match.group(2)}"].append((int(match.group(3)), file.name))
    return {key: sorted(value) for key, value in rois.items()}


def _read_tif(path: Path) -> np.ndarray:
    try:
        import tifffile
    except ImportError as exc:  # pragma: no cover - exercised only without optional dependency
        raise RuntimeError("prepare.py needs tifffile for GeoTIFF input") from exc
    return tifffile.imread(path).transpose(2, 0, 1)


def convert(item: tuple[str, list[tuple[int, str]]], source_root: str | Path,
            processed_root: str | Path, overwrite: bool = False) -> tuple[str, int | str]:
    roi, files = item
    source_root, processed_root = Path(source_root), Path(processed_root)
    out = processed_root / roi
    if (out / "done").exists() and not overwrite:
        return roi, "skip"
    tmp = processed_root / f".tmp_{roi}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    n = len(files)
    sar = np.lib.format.open_memmap(tmp / "sar.npy", "w+", np.float16, (n, 2, 256, 256))
    cloudy = np.lib.format.open_memmap(tmp / "cloudy.npy", "w+", np.int16, (n, 13, 256, 256))
    target = np.lib.format.open_memmap(tmp / "target.npy", "w+", np.int16, (n, 13, 256, 256))
    for i, (_, name) in enumerate(files):
        sar_raw = _read_tif(source_root / "s1" / name)
        cloudy_raw = _read_tif(source_root / "s2_cloudy" / name).astype(np.int32)
        target_raw = _read_tif(source_root / "s2_cloudfree" / name).astype(np.int32)
        if sar_raw.shape != (2, 256, 256) or cloudy_raw.shape != target_raw.shape != (13, 256, 256):
            raise ValueError(f"{name}: expected (2,256,256), (13,256,256), got "
                             f"{sar_raw.shape}, {cloudy_raw.shape}, {target_raw.shape}")
        sar[i] = norm_sar(sar_raw)
        cloudy[i], target[i] = clip_opt(cloudy_raw), clip_opt(target_raw)
    for value in (sar, cloudy, target):
        value.flush()
    metadata = compute_cloud_metadata(np.asarray(cloudy), np.asarray(target))
    # Windows refuses to rename a directory while its memmap files are open.
    for value in (sar, cloudy, target):
        mmap = getattr(value, "_mmap", None)
        if mmap is not None:
            mmap.close()
    del sar, cloudy, target
    np.save(tmp / "cloud.npy", metadata)
    (tmp / "patches.txt").write_text("\n".join(f"p{patch}" for patch, _ in files))
    (tmp / "done").write_text(str(n))
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(out)
    return roi, n


def prepare(cfg: dict, workers: int = 1, overwrite: bool = False, allow_small: bool = False) -> None:
    source_root, processed_root = Path(cfg["source_root"]), Path(cfg["processed_root"])
    processed_root.mkdir(parents=True, exist_ok=True)
    rois = index(source_root)
    total = sum(len(files) for files in rois.values())
    if not allow_small and (len(rois) != 175 or total != 122218):
        raise ValueError(f"official SEN12MS-CR release expected 175 ROIs / 122218 triplets, got {len(rois)} / {total}")
    items = sorted(rois.items(), key=lambda pair: -len(pair[1]))
    if workers <= 1:
        results = (convert(item, source_root, processed_root, overwrite) for item in items)
    else:
        # Each worker receives explicit paths; no environment variables or host assumptions.
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(convert, items, [source_root] * len(items), [processed_root] * len(items),
                           [overwrite] * len(items))
    try:
        for result in results:
            print(*result, flush=True)
    finally:
        if workers > 1:
            pool.shutdown()
    print(f"prepared {len(rois)} ROIs / {total} triplets", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--source-root")
    parser.add_argument("--processed-root")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-small", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, {"data_root": args.data_root})
    if args.source_root:
        cfg["source_root"] = str(Path(args.source_root))
    if args.processed_root:
        cfg["processed_root"] = str(Path(args.processed_root))
    prepare(cfg, workers=args.workers if args.workers is not None else int(cfg.get("prepare_workers", 1)),
            overwrite=args.overwrite, allow_small=args.allow_small or bool(cfg.get("allow_small", False)))


if __name__ == "__main__":
    main()

