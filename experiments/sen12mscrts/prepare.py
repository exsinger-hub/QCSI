"""Construct the 9/5/13-ROI natural-cloud cohort without resampling pixels."""

import concurrent.futures
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine

from .common import cloud_score, dump, norm_sar
from .config import load, parser, path, splits

PATCH = re.compile(r"patch_(\d+)\.tif$")
DATE = re.compile(r"_(\d{4}-\d{2}-\d{2})_patch_")


@lru_cache(maxsize=1)
def detector(threshold, average_over, dilation_size):
    from s2cloudless import S2PixelCloudDetector

    return S2PixelCloudDetector(
        threshold=threshold, all_bands=True, average_over=average_over, dilation_size=dilation_size
    )


class GridMismatch(RuntimeError):
    """The native pixel pairing cannot be used without changing the protocol."""


def verify_native_pairing(sar_grid, optical_grid):
    if not sar_grid["crs"] or not optical_grid["crs"]:
        raise GridMismatch("Missing CRS")
    for key in ("crs", "width", "height"):
        if sar_grid[key] != optical_grid[key]:
            raise GridMismatch(f"SAR/optical {key} mismatch")
    sar = Affine(*sar_grid["transform"][:6])
    optical = Affine(*optical_grid["transform"][:6])
    mapping = ~sar * optical
    offsets = []
    for col in [0.5, optical_grid["width"] - 0.5]:
        for row in [0.5, optical_grid["height"] - 0.5]:
            x, y = mapping * (col, row)
            offsets.append([float(x - col), float(y - row)])
    maximum = float(np.abs(offsets).max())
    if maximum >= 0.5:
        raise GridMismatch(f"Nearest pixel indices differ: {maximum} pixel offset")
    return {
        "rule": "same_crs_shape_and_identity_nearest_pixel_indices_at_all_centers",
        "max_abs_center_offset_pixels": maximum,
        "corner_center_offsets_pixels": offsets,
        "sar_grid": sar_grid,
        "optical_grid": optical_grid,
        "resampling_applied": False,
    }


def read(filename, channels, image_size=256, expected_grid=None):
    with rasterio.open(filename) as ds:
        arr = ds.read()
        grid = {
            "crs": ds.crs.to_wkt() if ds.crs else None,
            "transform": list(ds.transform),
            "height": ds.height,
            "width": ds.width,
        }
    if expected_grid is not None and grid != expected_grid:
        raise GridMismatch(f"Optical grids differ: {filename}")
    if arr.shape != (channels, image_size, image_size):
        raise ValueError(f"bad_shape:{arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite_pixels")
    return arr, grid


def date_selection(coverage, threshold=0.001):
    """Lowest-coverage target, then earliest three non-target cloudy dates."""
    target = min(range(30), key=lambda i: (float(coverage[i]), i))
    if coverage[target] > threshold:
        return None
    cloudy = [i for i in range(30) if i != target and coverage[i] > threshold]
    inputs = cloudy[:3]
    fallback = len(inputs) < 3
    for i in range(30):
        if len(inputs) == 3:
            break
        if i != target and i not in inputs:
            inputs.append(i)
    return sorted(inputs), target, fallback


def process_patch(item):
    cfg, roi, patch, s1, paths = item
    opts = cfg["prepare"]
    out = path(cfg, "prepared") / roi / f"{patch}.npz"
    rec = {"roi": roi, "patch": patch, "status": "excluded"}
    try:
        if s1 is None or any(p is None for p in paths):
            raise ValueError("missing_acquisition")
        radar, sar_grid = read(s1, 2, opts["image_size"])
        first, grid = read(paths[0], 13, opts["image_size"])
        pairing = verify_native_pairing(sar_grid, grid)
        optical = np.stack([first] + [read(p, 13, opts["image_size"], grid)[0] for p in paths[1:]])
        rec.update(
            grid=grid,
            registration="official_native_pixel_pairing_verified_no_resampling",
            grid_pairing=pairing,
        )
        cloud_detector = detector(
            opts["cloud_threshold"], opts["cloud_average_over"], opts["cloud_dilation_size"]
        )
        # The detector sees nonnegative raw reflectance, without clipping at 10000.
        masks = cloud_detector.get_cloud_masks(
            np.maximum(optical, 0).astype(np.float32).transpose(0, 2, 3, 1) / 10000,
            num_threads=opts["cloud_threads"],
        )
        coverage = masks.mean((1, 2))
        rec["s2cloudless_coverage"] = coverage.tolist()
        selection = date_selection(coverage, opts["target_max_coverage"])
        if selection is None:
            raise ValueError("no_clear_target_at_0.001")
        inputs, target, fallback = selection
        # Published preprocessing truncates reflectances to int16 before division.
        x = np.clip(optical[inputs], 0, 10000).astype(np.int16)
        y = np.clip(optical[target], 0, 10000).astype(np.int16)
        scores = np.stack([cloud_score(z.astype(np.float32) / 10000) for z in x])
        dates = [DATE.search(str(p)).group(1) for p in paths]
        raw = path(cfg, "raw")
        rec.update(
            status="included",
            input_indices=inputs,
            target_index=target,
            sar_index=0,
            input_dates=[dates[i] for i in inputs],
            target_date=dates[target],
            sar_date=DATE.search(str(s1)).group(1),
            fallback=fallback,
            cloud_score=scores.mean((1, 2)).tolist(),
            cloud_fraction=(scores > 0.2).mean((1, 2)).tolist(),
            paths={
                "sar": Path(s1).relative_to(raw).as_posix(),
                "input": [Path(paths[i]).relative_to(raw).as_posix() for i in inputs],
                "target": Path(paths[target]).relative_to(raw).as_posix(),
            },
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        # Retain the float16 SAR storage round-trip used before float32 packing.
        np.savez(tmp, sar=norm_sar(radar).astype(np.float16), opt=x, target=y)
        tmp.replace(out)
    except (ValueError, rasterio.errors.RasterioIOError) as error:
        rec["status"] = "excluded"
        rec["reason"] = str(error)
    return rec


def pack_roi(cfg, roi, records):
    root = path(cfg, "prepared") / roi
    height = cfg["prepare"]["image_size"]
    shard_size = cfg["prepare"]["shard_size"]
    target = root / "packed"
    target.mkdir(parents=True, exist_ok=True)
    rows = sorted(records, key=lambda r: r["patch"])
    shards = []
    for start in range(0, len(rows), shard_size):
        batch = rows[start : start + shard_size]
        filename = target / f"{start:06d}.npy"
        temp = filename.with_suffix(".tmp.npy")
        array = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.float32, shape=(len(batch), 54, height, height)
        )
        for i, row in enumerate(batch):
            with np.load(root / f'{row["patch"]}.npz', allow_pickle=False) as src:
                sar = src["sar"].astype(np.float32)
                opt = src["opt"].astype(np.float32) / 10000
                target_image = src["target"].astype(np.float32) / 10000
            value = np.concatenate([sar, opt.reshape(39, height, height), target_image], axis=0)
            if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
                raise ValueError(f'Invalid normalized patch: {roi}/{row["patch"]}')
            array[i] = value
        array.flush()
        del array
        temp.replace(filename)
        shards.append(
            {"file": filename.relative_to(root).as_posix(), "patches": [r["patch"] for r in batch]}
        )
    dump(
        root / "packed.json",
        {
            "format": "normalized_fp32_memmap_shards_v1",
            "roi": roi,
            "n_patches": len(rows),
            "shards": shards,
        },
    )


def build_roi(cfg, roi):
    base = path(cfg, "raw") / roi

    def files(folder):
        return {
            int(PATCH.search(p.name).group(1)): p
            for p in folder.glob("*.tif")
            if PATCH.search(p.name)
        }

    s1 = files(base / "S1/0")
    s2 = [files(base / "S2" / str(t)) for t in range(30)]
    if not s1 or not all(s2):
        raise ValueError(f"Incomplete source ROI: {roi}; need S1/0 and S2/0..29")
    patch_ids = sorted(set(s1).union(*(set(d) for d in s2)))
    tasks = [(cfg, roi, p, s1.get(p), [d.get(p) for d in s2]) for p in patch_ids]
    if cfg["prepare"]["workers"] > 1:
        with concurrent.futures.ProcessPoolExecutor(cfg["prepare"]["workers"]) as pool:
            records = list(pool.map(process_patch, tasks))
    else:
        records = list(map(process_patch, tasks))
    included = [r for r in records if r["status"] == "included"]
    excluded = [r for r in records if r["status"] != "included"]
    result = {
        "roi": roi,
        "n_included": len(included),
        "n_excluded": len(excluded),
        "included": included,
        "excluded": excluded,
    }
    dump(path(cfg, "prepared") / roi / "manifest.json", result)
    if not included:
        raise ValueError(f"No eligible patches for ROI {roi}; see its manifest")
    pack_roi(cfg, roi, included)
    return result


def main(argv=None):
    ap = parser(__doc__)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--roi", help="Prepare a single selected ROI")
    args = ap.parse_args(argv)
    cfg = load(args)
    if args.workers is not None:
        cfg["prepare"]["workers"] = args.workers
    selected = splits(cfg)
    if args.roi:
        if args.roi not in sum(selected.values(), []):
            raise ValueError("ROI is outside the selected cohort")
        build_roi(cfg, args.roi)
        return
    summary = {}
    for split, rois in selected.items():
        results = [build_roi(cfg, roi) for roi in rois]
        summary[split] = {
            "rois": rois,
            "n_roi": len(rois),
            "n_included": sum(r["n_included"] for r in results),
            "n_excluded": sum(r["n_excluded"] for r in results),
        }
    dump(path(cfg, "prepared") / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
