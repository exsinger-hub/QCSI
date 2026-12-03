"""Summarize zero-fill ablations in the schemas of
``results/sar/unet/sar_zerofill.json`` and
``results/sar/transformer/zerofill.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import load, roi_boot, roi_means
from .data import load_config, roi_cloud


def analyze_zero_fill(cfg: dict, step: int, result_file: str | None = None,
                      allow_partial: bool = False, draws: int | None = None) -> Path:
    root = Path(cfg["out"])
    paths = [root / f"fold{k}" / f"zerofill_fold{k}_step{step}.npz" for k in range(5)]
    existing = [path for path in paths if path.exists()]
    if not allow_partial and len(existing) != 5:
        raise FileNotFoundError("missing zero-fill files: " + ", ".join(str(p) for p in paths if not p.exists()))
    d = load(existing)
    cloud_fraction = np.asarray([roi_cloud(cfg["processed_root"], roi, int(patch))[1]
                                 for roi, patch in zip(d["roi"], d["patch"])])
    all_patches, high = np.ones(len(cloud_fraction), bool), cloud_fraction >= 0.5
    rng = np.random.default_rng(2027)
    draws = int(draws if draws is not None else cfg.get("bootstrap_draws", cfg.get("analysis", {}).get("bootstrap_draws", 10000)))
    result = {"note": "exploratory zero-fill analysis", "step": step, "n_patches": int(len(cloud_fraction))}
    for source, removal, zero in (("optical", "rm_opt", "zf_opt"), ("sar", "rm_sar", "zf_sar")):
        utility_removal = d[f"{removal}_ssim"] - d["keep_ssim"]
        utility_zero = d[f"{zero}_ssim"] - d["keep_ssim"]
        for name, selected in (("all", all_patches), ("highcloud", high)):
            result[f"{source}_{name}"] = {
                "removal_dssim": roi_boot(roi_means(d, utility_removal, selected, int(cfg.get("min_roi_primary", 10))), rng, draws),
                "zerofill_dssim": roi_boot(roi_means(d, utility_zero, selected, int(cfg.get("min_roi_primary", 10))), rng, draws),
                "patch_sign_agreement": float((np.sign(utility_removal[selected]) == np.sign(utility_zero[selected])).mean()),
                "zerofill_minus_removal_ssim": roi_boot(roi_means(d, d[f"{zero}_ssim"] - d[f"{removal}_ssim"], selected,
                                                                    int(cfg.get("min_roi_primary", 10))), rng, draws),
            }
    if result_file:
        output = Path(result_file)
    else:
        output = Path(cfg.get("analysis", {}).get("zerofill_file", "zerofill.json"))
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
    analyze_zero_fill(cfg, args.step, args.result, args.allow_partial, args.draws)


if __name__ == "__main__":
    main()

