"""Rigid T1-to-T2 alignment and approximate brain support; results/ixi/eligible.json."""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, Delaunay, QhullError
from .common import MODS, save, read, largest, normalize, sample_indices
from .config import data_path, parse_config

MASK_VERSION = "otsu-axial-convex-envelope-v2"


def axial_hull(mask):
    """Conservative support envelope; not a validated skull-stripper."""
    edge = mask & ~ndi.binary_erosion(mask)
    points = np.column_stack(np.where(edge))
    out = np.zeros_like(mask, dtype=bool)
    if len(points) < 3:
        return out
    try:
        hull = ConvexHull(points)
        tri = Delaunay(points[hull.vertices])
        lo = points.min(0)
        hi = points.max(0) + 1
        yy, xx = np.mgrid[lo[0] : hi[0], lo[1] : hi[1]]
        out[lo[0] : hi[0], lo[1] : hi[1]] = (
            tri.find_simplex(np.column_stack([yy.ravel(), xx.ravel()]), tol=1e-6) >= 0
        ).reshape(yy.shape)
    except QhullError:
        pass
    return out


def prepare(cfg, row):
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    start = time.time()
    sid = row["subject"]
    out = data_path(cfg, "prepared") / sid
    options = cfg["preprocessing"]
    size = options["image_size"]
    if (out / "meta.json").exists():
        cached = read(out / "meta.json")
        if (
            cached.get("mask_version") != MASK_VERSION
            or cached.get("image_size") != size
            or cached.get("seed") != cfg["seed"]
        ):
            raise ValueError("Prepared data settings differ; select a separate data root")
        return cached
    out.mkdir(parents=True, exist_ok=True)
    volumes = {
        m: sitk.ReadImage(str(data_path(cfg, "raw") / row["files"][m]), sitk.sitkFloat32)
        for m in MODS
    }
    for mod, im in volumes.items():
        if im.GetDimension() != 3 or not np.isfinite(sitk.GetArrayViewFromImage(im)).all():
            raise ValueError(f"{mod}: invalid volume")
    fixed = sitk.DICOMOrient(volumes["T2"], "LPS")
    moving = volumes["T1"]
    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.15, cfg["seed"])
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=150,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(initial, inPlace=False)
    # Evaluation metrics are diagnostic only and NEVER used to exclude low-quality scans.
    reg.SetMetricSamplingStrategy(reg.NONE)
    before = float(reg.MetricEvaluate(fixed, moving))
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    tx = reg.Execute(fixed, moving)
    stop = reg.GetOptimizerStopConditionDescription()
    if not np.isfinite(reg.GetMetricValue()):
        raise ValueError("nonfinite registration metric")
    sampled_final = float(reg.GetMetricValue())
    reg.SetInitialTransform(tx, inPlace=False)
    reg.SetMetricSamplingStrategy(reg.NONE)
    after = float(reg.MetricEvaluate(fixed, moving))
    aligned = {
        "T2": fixed,
        "T1": sitk.Resample(moving, fixed, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32),
        "PD": sitk.Resample(
            volumes["PD"],
            fixed,
            sitk.Transform(3, sitk.sitkIdentity),
            sitk.sitkLinear,
            0.0,
            sitk.sitkFloat32,
        ),
    }
    sitk.WriteTransform(tx, str(out / "T1_to_T2.tfm"))
    arr = {m: sitk.GetArrayFromImage(aligned[m]) for m in MODS}
    otsu = sitk.GetArrayFromImage(sitk.OtsuThreshold(fixed, 0, 1, 128)).astype(bool)
    mask = largest(ndi.binary_opening(otsu, iterations=1))
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    # The published support includes axial convex hulls before erosion.
    mask = np.stack([axial_hull(m) for m in mask])
    mask = largest(ndi.binary_erosion(mask, iterations=1))
    mask = np.stack([ndi.binary_fill_holes(m) for m in mask])
    if mask.sum() < options["minimum_mask_voxels"]:
        raise ValueError("empty/small approximate brain mask")
    mask_img = sitk.GetImageFromArray(mask.astype("uint8"))
    mask_img.CopyInformation(fixed)
    sitk.WriteImage(mask_img, str(out / "brain_mask.nii.gz"))
    for m in MODS:
        sitk.WriteImage(aligned[m], str(out / f"{m}_aligned.nii.gz"))
    area = mask.sum(axis=(1, 2))
    zs = np.where(area >= 0.25 * area.max())[0]
    images = []
    masks = []
    kept = []
    for z in zs:
        stack = np.stack(
            [
                normalize(
                    ndi.zoom(arr[m][z], (size / arr[m].shape[1], size / arr[m].shape[2]), order=1)
                )
                for m in MODS
            ]
        )
        resized = (
            ndi.zoom(mask[z].astype("uint8"), (size / mask.shape[1], size / mask.shape[2]), order=0)
            > 0
        )
        if resized.sum() < options["minimum_slice_pixels"]:
            continue
        images.append(stack)
        masks.append(resized)
        kept.append(int(z))
    if len(images) < options["minimum_slices"]:
        raise ValueError("too few eligible slices")
    np.save(out / "images.npy", np.stack(images).astype("float16"))
    np.save(out / "masks.npy", np.stack(masks).astype("uint8"))
    meta = {
        **row,
        "n_slices": len(images),
        "axial_indices": kept,
        "evaluation_indices": sample_indices(len(images)),
        "mask_method": "T2 Otsu+largest3d+opening+closing+holefill+axial convex hull+erosion+axial fill; approximate support",
        "mask_version": MASK_VERSION,
        "image_size": size,
        "seed": cfg["seed"],
        "mask_fraction": float(mask.mean()),
        "spacing": fixed.GetSpacing(),
        "size": fixed.GetSize(),
        "direction": fixed.GetDirection(),
        "origin": fixed.GetOrigin(),
        "registration_initial_mattes_mi": before,
        "registration_final_mattes_mi": after,
        "registration_optimizer_sampled_metric": sampled_final,
        "registration_stop": stop,
        "registration_seconds": time.time() - start,
        "transform_parameters": list(tx.GetParameters()),
        "normalization": "per-slice minmax [0,1]",
    }
    save(out / "meta.json", meta)
    return meta


def run(cfg):
    rows = read(data_path(cfg, "split"))["subjects"]
    successes, failures = [], []
    with ProcessPoolExecutor(max_workers=cfg["preprocessing"]["workers"]) as pool:
        futures = {pool.submit(prepare, cfg, row): row for row in rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                meta = future.result()
                successes.append(meta)
                print("Prepared", row["subject"], meta["n_slices"], flush=True)
            except Exception as exc:
                failures.append({**row, "error": repr(exc)})
                print("Failed", row["subject"], repr(exc), flush=True)
    counts = {
        split: sum(r["split"] == split for r in successes) for split in ("train", "val", "test")
    }
    save(
        data_path(cfg, "preprocessing_report"),
        {"subjects": successes, "failures": failures, "counts": counts},
    )
    if counts["test"] < cfg["dataset"]["minimum_test_subjects"]:
        raise ValueError("Too few prepared test subjects; inspect preprocessing.json")
    result = {
        "subjects": [
            {key: row[key] for key in ("subject", "site", "split", "n_slices")} for row in successes
        ]
    }
    save(data_path(cfg, "eligible"), result)
    return result


def main(argv=None):
    cfg, _ = parse_config(__doc__, argv)
    run(cfg)


if __name__ == "__main__":
    main()
