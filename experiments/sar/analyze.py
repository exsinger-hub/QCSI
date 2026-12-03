"""Summarize cross-fitted per-patch outcomes into the paper JSON schema.

The default output is ``sar_results.json`` (matching
``results/sar/unet/sar_results.json`` and
``results/sar/transformer/sar_results.json``).  Effects are signed so positive
values favor deletion.  Intervention endpoints average patches within ROI and
then bootstrap whole ROIs with 10,000 draws (seed 2027); the E4
AUROC interval inside this file uses 2,000 draws (see ``e4_bootstrap_10000.py``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .data import LOWER_BETTER, load_config

BINS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0001)
SEED = 2027


def load(paths: list[Path]) -> dict[str, np.ndarray]:
    if not paths:
        raise ValueError("no evaluation files supplied")
    parts = [dict(np.load(path, allow_pickle=False)) for path in paths]
    keys = parts[0].keys()
    return {key: np.concatenate([part[key] for part in parts]) for key in keys}


def roi_boot(values: np.ndarray, rng: np.random.Generator, draws: int = 10000) -> dict[str, Any]:
    values = np.asarray(values, float)
    if len(values) == 0:
        raise ValueError("ROI endpoint has no eligible ROIs")
    idx = rng.integers(0, len(values), (draws, len(values)))
    means = values[idx].mean(1)
    return {"mean": float(values.mean()),
            "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "n_roi": int(len(values))}


def roi_means(data: dict[str, np.ndarray], value: np.ndarray, selection: np.ndarray,
              min_n: int) -> np.ndarray:
    output = []
    for roi in np.unique(data["roi"]):
        selected = (data["roi"] == roi) & selection
        if selected.sum() >= min_n:
            output.append(np.asarray(value)[selected].mean())
    return np.asarray(output, float)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    score, label = np.asarray(score), np.asarray(label).astype(bool)
    if len(score) == 0 or label.sum() == 0 or label.sum() == len(label):
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(sorted_score), float)
    i = 0
    while i < len(sorted_score):
        j = i
        while j + 1 < len(sorted_score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    restored = np.empty(len(score), float)
    restored[order] = ranks
    n_pos, n_neg = label.sum(), (~label).sum()
    return float((restored[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def clustered_auroc(data: dict[str, np.ndarray], score: np.ndarray, label: np.ndarray,
                    keep: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> dict[str, Any]:
    rois = np.unique(data["roi"][keep])
    by_roi = {roi: np.where(keep & (data["roi"] == roi))[0] for roi in rois}
    point = auroc(score[keep], label[keep])
    boots = []
    for _ in range(draws):
        chosen = np.concatenate([by_roi[roi] for roi in rng.choice(rois, len(rois))])
        if 0 < label[chosen].sum() < len(chosen):
            boots.append(auroc(score[chosen], label[chosen]))
    if not boots:
        boots = [point]
    return {"auroc": point,
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_roi": int(len(rois)), "n_pos": int(label[keep].sum()),
            "n_neg": int((~label[keep].astype(bool)).sum())}


def delta(data: dict[str, np.ndarray], metric: str, deleted: str) -> np.ndarray:
    """Deletion minus keep-all, signed positive for deletion benefit."""

    retained = {"opt": "sar", "sar": "opt"}[deleted]
    value = data[f"{retained}_{metric}"] - data[f"keep_{metric}"]
    return -value if metric in LOWER_BETTER else value


def _output_path(cfg: dict, value: str | None, default_name: str) -> Path:
    if value:
        path = Path(value)
    else:
        path = Path(cfg.get("analysis", {}).get("result_file", default_name))
    if not path.is_absolute():
        path = Path(cfg["_repo_root"]) / path
    return path


def _eval_paths(cfg: dict, root: Path, step: int, allow_partial: bool) -> list[Path]:
    paths = [root / f"fold{k}" / f"eval_fold{k}_step{step}.npz" for k in range(5)]
    existing = [path for path in paths if path.exists()]
    if not allow_partial and len(existing) != len(paths):
        missing = [str(path) for path in paths if not path.exists()]
        raise FileNotFoundError("missing cross-fitted evaluations: " + ", ".join(missing))
    if not existing:
        raise FileNotFoundError("no cross-fitted evaluation files")
    return existing


def analyze(cfg: dict, step: int | None = None, result_file: str | None = None,
            allow_partial: bool = False, draws: int | None = None, e4_draws: int | None = None) -> Path:
    root = Path(cfg["out"])
    actual_step = int(step if step is not None else cfg.get("selected_step", cfg.get("analysis", {}).get("selected_step", 0)))
    draws = int(draws if draws is not None else cfg.get("bootstrap_draws", cfg.get("analysis", {}).get("bootstrap_draws", 10000)))
    e4_draws = int(e4_draws if e4_draws is not None else cfg.get("e4_bootstrap_draws", cfg.get("analysis", {}).get("e4_bootstrap_draws", 2000)))
    data = load(_eval_paths(cfg, root, actual_step, allow_partial))
    if not allow_partial and len(np.unique(data["roi"])) != 175:
        raise AssertionError("cross-fitting must cover all 175 ROIs")
    rng = np.random.default_rng(SEED)
    result: dict[str, Any] = {"step": actual_step, "n_patches": int(len(data["roi"]))}
    high = data["cloud_frac"] >= 0.5
    min_primary = int(cfg.get("min_roi_primary", cfg.get("analysis", {}).get("min_roi_primary", 10)))
    min_curve = int(cfg.get("min_roi_curve", cfg.get("analysis", {}).get("min_roi_curve", 5)))
    result["E1_opt_deletion_dssim_highcloud"] = roi_boot(roi_means(data, delta(data, "ssim", "opt"), high, min_primary), rng, draws)
    result["E1_sens_threshold_0.25"] = roi_boot(roi_means(data, delta(data, "ssim", "opt"), data["cloud_frac"] >= 0.25, min_primary), rng, draws)
    result["E1_sens_change_frac"] = roi_boot(roi_means(data, delta(data, "ssim", "opt"), data["change_frac"] >= 0.5, min_primary), rng, draws)

    curve = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        selected = (data["cloud_frac"] >= lo) & (data["cloud_frac"] < hi)
        row: dict[str, Any] = {"bin": [lo, min(hi, 1.0)], "n_patch": int(selected.sum())}
        for who in ("opt", "sar"):
            for metric in ("ssim", "psnr", "mae", "sam", "hfen"):
                values = roi_means(data, delta(data, metric, who), selected, min_curve)
                if len(values) >= 3:
                    row[f"{who}_del_{metric}"] = roi_boot(values, rng, draws)
        curve.append(row)
    result["E2_E5_curve_by_cloud_frac"] = curve
    result["E3_opt_deletion_highcloud_by_metric"] = {
        metric: roi_boot(roi_means(data, delta(data, metric, "opt"), high, min_primary), rng, draws)
        for metric in ("ssim", "ssim_rgb", "psnr", "mae", "sam", "hfen")}
    result["E5_sar_deletion_all"] = {
        metric: roi_boot(roi_means(data, delta(data, metric, "sar"), np.ones(len(data["roi"]), bool), min_primary), rng, draws)
        for metric in ("ssim", "psnr", "sam")}

    positive, negative = data["change_frac"] >= 0.5, data["change_frac"] < 0.1
    keep = positive | negative
    result["E4_detection"] = {
        "unary_cloud_score": clustered_auroc(data, data["cloud_score"], positive, keep, rng, e4_draws),
        "relational_singleton_disagreement": clustered_auroc(data, data["rel_dis"], positive, keep, rng, e4_draws)}

    official = root / "official" / f"eval_official_test_step{actual_step}.npz"
    if official.exists():
        off = load([official])
        all_patches = np.ones(len(off["roi"]), bool)
        result["E6_official_test_keepall"] = {
            metric: {"roi_level": roi_boot(roi_means(off, off[f"keep_{metric}"], all_patches, 1), rng, draws),
                     "patch_mean": float(off[f"keep_{metric}"].mean())}
            for metric in ("ssim", "ssim_rgb", "psnr", "mae", "sam")}
        result["E6_official_test_opt_deletion_dssim"] = roi_boot(
            roi_means(off, delta(off, "ssim", "opt"), all_patches, 1), rng, draws)
    elif not allow_partial:
        raise FileNotFoundError(official)

    output = _output_path(cfg, result_file, "sar_results.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, allow_nan=False))
    print(json.dumps({key: result[key] for key in result if key.startswith(("E1", "E4", "E6_official_test_opt"))}, indent=1))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--result")
    parser.add_argument("--draws", type=int)
    parser.add_argument("--e4-draws", type=int)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--data-root")
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = load_config(args.config, {"data_root": args.data_root, "out": args.out})
    analyze(cfg, args.step, args.result, args.allow_partial, args.draws, args.e4_draws)


if __name__ == "__main__":
    main()

