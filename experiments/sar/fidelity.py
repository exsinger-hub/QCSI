"""Bootstrap official-test fidelity with patch-weighted ROI resampling.

The output follows ``results/sar/fidelity_patch_bootstrap.json``.  Pass a
second config to include both architectures in one report; without it the
report contains the architecture selected by the supplied config.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .analyze import load
from .data import load_config

METRICS = ("ssim", "ssim_rgb", "psnr", "mae", "sam")


def patch_weighted_bootstrap(data: dict[str, np.ndarray], metric: str,
                             rng: np.random.Generator, draws: int) -> dict:
    values = np.asarray(data[f"keep_{metric}"], float)
    rois = np.unique(data["roi"])
    by_roi = {roi: values[data["roi"] == roi] for roi in rois}
    sums = np.asarray([by_roi[roi].sum() for roi in rois], float)
    counts = np.asarray([len(by_roi[roi]) for roi in rois], int)
    pick = rng.integers(0, len(rois), (draws, len(rois)))
    draw_means = sums[pick].sum(1) / counts[pick].sum(1)
    return {"mean": float(values.mean()),
            "ci95": np.percentile(draw_means, [2.5, 97.5]).tolist(),
            "n_roi": int(len(rois)), "n_patches": int(len(values)),
            "source_array": f"keep_{metric}"}


def _one(cfg: dict, step: int) -> tuple[str, dict, Path]:
    architecture = str(cfg.get("architecture", "unet")).lower()
    path = Path(cfg["out"]) / "official" / f"eval_official_test_step{step}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    return architecture, load([path]), path


def run_fidelity(cfg: dict, step: int | None = None, other_config: str | None = None,
                 other_step: int | None = None, result: str | None = None,
                 draws: int = 10000) -> Path:
    selected = int(step if step is not None else cfg.get("selected_step", cfg.get("analysis", {}).get("selected_step", 0)))
    records = [_one(cfg, selected)]
    if other_config:
        other = load_config(other_config)
        other_selected = int(other_step if other_step is not None else other.get("selected_step", other.get("analysis", {}).get("selected_step", 0)))
        records.append(_one(other, other_selected))
    report = {"bootstrap": {"draws": draws, "seed": 2027, "unit": "ROI cluster",
                             "estimand": "patch-weighted mean; bootstrap resamples whole ROIs and recomputes sum/count"},
              "sources": {}, "architectures": {}}
    for architecture, data, path in records:
        report["sources"][architecture] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        rng = np.random.default_rng(2027)
        report["architectures"][architecture] = {
            metric: patch_weighted_bootstrap(data, metric, rng, draws) for metric in METRICS}
    output = Path(result or cfg.get("analysis", {}).get("fidelity_file", "fidelity_patch_bootstrap.json"))
    if not output.is_absolute():
        output = Path(cfg["_repo_root"]) / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1, allow_nan=False))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--other-config")
    parser.add_argument("--other-step", type=int)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--result")
    parser.add_argument("--data-root")
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = load_config(args.config, {"data_root": args.data_root, "out": args.out})
    print(run_fidelity(cfg, args.step, args.other_config, args.other_step, args.result, args.draws))


if __name__ == "__main__":
    main()

