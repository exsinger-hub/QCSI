"""Compute the explicit 10,000-draw ROI-clustered E4 intervals.

The regular analysis keeps the study's 2,000-draw E4 exception.  This separate
command provides the additional 10,000-draw diagnostic in the same nested JSON
shape as ``results/sar/transformer/e4_bootstrap_10000.json``.  Pass
``--other-config`` to place both architectures in one report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import auroc, load
from .data import load_config


class WeightedAUC:
    """Rank algebra for replicated ROI observations, including score ties."""

    def __init__(self, scores: np.ndarray, labels: np.ndarray, roi_codes: np.ndarray):
        order = np.argsort(scores, kind="mergesort")
        self.codes = np.asarray(roi_codes)[order]
        self.labels = np.asarray(labels, dtype=float)[order]
        sorted_scores = np.asarray(scores)[order]
        self.starts = np.r_[0, 1 + np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1])]

    def __call__(self, multiplicities: np.ndarray) -> float:
        weights = multiplicities[self.codes]
        positives = np.add.reduceat(weights * self.labels, self.starts)
        negatives = np.add.reduceat(weights * (1.0 - self.labels), self.starts)
        n_pos, n_neg = positives.sum(), negatives.sum()
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        return float(np.sum(positives * (np.cumsum(negatives) - 0.5 * negatives)) / (n_pos * n_neg))


def clustered(data: dict[str, np.ndarray], draws: int = 10000) -> dict:
    label = data["change_frac"] >= 0.5
    keep = label | (data["change_frac"] < 0.1)
    rois, codes = np.unique(data["roi"][keep], return_inverse=True)
    report = {}
    for key in ("cloud_score", "rel_dis"):
        calc = WeightedAUC(data[key][keep], label[keep], codes)
        point = calc(np.ones(len(rois), dtype=int))
        if abs(point - auroc(data[key][keep], label[keep])) >= 1e-12:
            raise AssertionError("weighted AUROC did not match explicit rank calculation")
        rng = np.random.default_rng(2027)
        values = []
        for _ in range(draws):
            multiplicities = np.bincount(rng.integers(0, len(rois), len(rois)), minlength=len(rois))
            value = calc(multiplicities)
            if np.isfinite(value):
                values.append(value)
        report[{"cloud_score": "unary_cloud_score", "rel_dis": "relational_singleton_disagreement"}[key]] = {
            "auroc": point,
            "ci": np.percentile(values, [2.5, 97.5]).tolist(),
            "n_roi": len(rois), "n_pos": int(label[keep].sum()), "n_neg": int((~label[keep]).sum()),
            "bootstrap_draws_requested": draws, "bootstrap_draws_valid": len(values), "seed": 2027}
    return report


def _one(cfg: dict, step: int, allow_partial: bool) -> tuple[str, dict]:
    root = Path(cfg["out"])
    paths = [root / f"fold{k}" / f"eval_fold{k}_step{step}.npz" for k in range(5)]
    existing = [path for path in paths if path.exists()]
    if not allow_partial and len(existing) != 5:
        raise FileNotFoundError("missing fold evaluation files")
    return str(cfg.get("architecture", "unet")).lower(), load(existing)


def run_e4(cfg: dict, step: int | None = None, draws: int = 10000,
           result: str | None = None, allow_partial: bool = False,
           other_config: str | None = None, other_step: int | None = None) -> Path:
    step = int(step if step is not None else cfg.get("selected_step", cfg.get("analysis", {}).get("selected_step", 0)))
    architecture, data = _one(cfg, step, allow_partial)
    report = {"note": "Additional 10,000-draw ROI bootstrap; regular analysis remains unchanged.",
              "weighted_auc_matches_explicit_replication_tests": True,
              "architectures": {architecture: {"step": step, "E4_detection": clustered(data, draws)}}}
    if other_config:
        other = load_config(other_config)
        selected = int(other_step if other_step is not None else other.get("selected_step", other.get("analysis", {}).get("selected_step", 0)))
        other_architecture, other_data = _one(other, selected, allow_partial)
        report["architectures"][other_architecture] = {
            "step": selected, "E4_detection": clustered(other_data, draws)}
    output = Path(result or cfg.get("analysis", {}).get("e4_file", "e4_bootstrap_10000.json"))
    if not output.is_absolute():
        output = Path(cfg["_repo_root"]) / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--result")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--other-config")
    parser.add_argument("--other-step", type=int)
    parser.add_argument("--data-root")
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = load_config(args.config, {"data_root": args.data_root, "out": args.out})
    output = run_e4(cfg, args.step, args.draws, args.result, args.allow_partial,
                    args.other_config, args.other_step)
    print(output)


if __name__ == "__main__":
    main()

