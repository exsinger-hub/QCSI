"""Summarize fixed-input specialist controls (exploratory).

The output follows ``results/sar/unet/sar_specialists.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import load, roi_boot, roi_means
from .data import load_config


def analyze_specialists(cfg: dict, step: int, result_file: str | None = None,
                        allow_partial: bool = False, draws: int | None = None) -> Path:
    root = Path(cfg["out"])
    keep_paths = [root / "spec_keep" / f"eval_official_{which}_step{step}.npz" for which in ("validation", "test")]
    sar_paths = [root / "spec_sar" / f"eval_official_{which}_step{step}.npz" for which in ("validation", "test")]
    if not all(path.exists() for path in keep_paths + sar_paths):
        if not allow_partial:
            raise FileNotFoundError("specialist evaluations are incomplete")
        keep_paths = [path for path in keep_paths if path.exists()]
        sar_paths = [path for path in sar_paths if path.exists()]
    keep, sar = load(keep_paths), load(sar_paths)
    if not np.array_equal(keep["roi"], sar["roi"]) or not np.array_equal(keep["patch"], sar["patch"]):
        raise ValueError("specialist evaluations do not contain paired patches")
    data = {"roi": keep["roi"]}
    high = keep["cloud_frac"] >= 0.5
    draws = int(draws if draws is not None else cfg.get("bootstrap_draws", cfg.get("analysis", {}).get("bootstrap_draws", 10000)))
    rng = np.random.default_rng(2027)
    result = {"note": "exploratory; 20 official val+test ROIs", "step": step}
    for metric in ("ssim", "psnr", "sam"):
        difference = sar[f"sar_{metric}"] - keep[f"keep_{metric}"]
        if metric == "sam":
            difference = -difference
        result[f"retrain_opt_deletion_{metric}_highcloud"] = roi_boot(
            roi_means(data, difference, high, int(cfg.get("min_roi_primary", 10))), rng, draws)
        result[f"retrain_opt_deletion_{metric}_all"] = roi_boot(
            roi_means(data, difference, np.ones(len(difference), bool), 1), rng, draws)
    result["specialist_keep_ssim_all"] = float(keep["keep_ssim"].mean())
    result["specialist_sar_ssim_all"] = float(sar["sar_ssim"].mean())
    if result_file:
        output = Path(result_file)
    else:
        output = Path(cfg.get("analysis", {}).get("specialists_file", "specialists.json"))
    if not output.is_absolute():
        output = Path(cfg["_repo_root"]) / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, allow_nan=False))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--result")
    parser.add_argument("--draws", type=int)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--data-root")
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = load_config(args.config, {"data_root": args.data_root, "out": args.out})
    analyze_specialists(cfg, args.step, args.result, args.allow_partial, args.draws)


if __name__ == "__main__":
    main()

