"""Summarize per-case arrays with the frozen scientific JSON/CSV schemas.

References: results/sen12mscrts/results/N1_results.json,
results/sen12mscrts/patch_fidelity.json, results/sen12mscrts/cross_testbed_row.json,
and results/sen12mscrts/per_roi_endpoints.csv.
"""

import csv
import json
from pathlib import Path

import numpy as np

from .common import dump
from .config import load, parser, path
from .endpoints import compute
from .statistics import Statistics


def patch_fidelity(data, results, stats, source):
    groups = np.unique(data["roi"])
    n = len(groups)
    counts = np.array([sum(data["roi"] == group) for group in groups])
    metrics = {}
    for metric in ("ssim", "psnr", "sam", "mae", "rmse"):
        sums = np.array(
            [data[metric][data["roi"] == group, 14].astype(float).sum() for group in groups]
        )
        weights = stats.boot_weights(n)
        draws = (weights @ sums) / (weights @ counts)
        metrics[metric] = {
            "mean": float(sums.sum() / counts.sum()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist() if n >= 3 else None,
            "n_roi": n,
            "n_patches": int(counts.sum()),
            "original_float32_patch_mean": results["E1_keep_all"][metric]["patch_mean"],
            "source": source + "#" + metric + "[:,14]",
            "estimator": "patch-weighted mean, whole-ROI bootstrap; not ROI-macro CI",
        }
    return {
        "bootstrap_draws": stats.draws,
        "bootstrap_seed": stats.seed,
        "input_sha256": None,
        "metrics": metrics,
    }


def cross_testbed_row(results, stats):
    benefit_path = "/E5_harm_detection_and_benefit_prediction/benefit_prediction/models/combined"
    oracle_path = "/E4_full_lattice/best_single_gain_over_keep"

    def metric(field, point="mean"):
        value = results
        for key in field.strip("/").split("/"):
            value = value.get(key, {})
        # Keep these legacy key names so existing figure readers can resolve them.
        return {
            "mean": value.get(point),
            "ci95": value.get("ci95"),
            "source": {"record": "N1_results.json", "field": field + "/" + point},
            "ci_source": {"record": "N1_results.json", "field": field + "/ci95"},
        }

    return {
        "id": "sen12mscrts",
        "label": "SEN12MS-CR-TS",
        "policy": None,
        "detection_channel": None,
        "metrics": {"benefit": metric(benefit_path, "auroc"), "oracle": metric(oracle_path)},
        "n_roi": results["n_roi"],
        "n_patches": results["n_patches"],
        "natural_K": 4,
        "definitions": {
            "benefit": f"Combined input-only optical logistic predictor of LOO deltaSSIM > {stats.delta:g}; official-validation fit, official-test pooled source-unit AUC; whole-ROI clustered CI, no test fitting.",
            "oracle": "ROI-macro max(0, four single-deletion deltaSSIM) over all test patches; zero margin; single-deletion, not full-lattice oracle.",
            "ci": f"{stats.draws} ROI-cluster draws, PCG64 multinomial, seed {stats.seed}; marginal percentile 95%; classifiers fixed.",
            "units": f'13-band SSIM for gain; AUROC for benefit; bootstrap n={results["n_roi"]} ROIs.',
        },
        "omitted": {
            "detection": "No independent corruption/cloud-reference label or detector AUROC.",
            "label_gain": "No case-level designated-source label-drop policy. E2 optical-cloud/peer strata are separately reported, not interchangeable.",
            "label_harm": "No label-drop selected-action/harm outcomes.",
            "learned_gain": "No executable learned action rule or threshold.",
            "learned_harm": "No executable learned action/harm outcomes.",
        },
    }


def roi_rows(value, stats, field=""):
    if isinstance(value, dict):
        if "roi_means" in value:
            for roi, mean in value["roi_means"].items():
                yield {
                    "field": field,
                    "roi": roi,
                    "mean": mean,
                    "n_units": stats.counts[id(value)][roi],
                }
        else:
            for key, child in value.items():
                yield from roi_rows(child, stats, field + "/" + str(key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from roi_rows(child, stats, field + "/" + str(i))


def read_arrays(filename):
    with np.load(filename, allow_pickle=False) as data:
        return dict(data)


def summarize(cfg):
    data = read_arrays(path(cfg, "test_arrays"))
    val = read_arrays(path(cfg, "validation_arrays"))
    if set(data["roi"]) & set(val["roi"]):
        raise ValueError("Validation and test ROIs overlap")
    stats = Statistics(cfg)
    endpoints = compute(data, val, stats)
    result = {
        "status": "complete",
        "purpose": "held_out_test_endpoints",
        "plan_sha256": None,
        "bootstrap_draws": stats.draws,
        "bootstrap_seed": stats.seed,
        "unit": "ROI",
        "n_roi": len(np.unique(data["roi"])),
        "n_patches": len(data["roi"]),
        "test_arrays_sha256": None,
        "validation_arrays_sha256": None,
        "published_context": json.loads(path(cfg, "published_context").read_text()),
        "provenance": {},
        **endpoints,
    }
    output = Path(cfg["out"])
    dump(output / "N1_results.json", result)
    dump(
        output / "patch_fidelity.json",
        patch_fidelity(data, result, stats, path(cfg, "test_arrays").name),
    )
    dump(output / "cross_testbed_row.json", cross_testbed_row(result, stats))
    with (output / "per_roi_endpoints.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["field", "roi", "mean", "n_units"])
        writer.writeheader()
        writer.writerows(roi_rows(endpoints, stats))
    print(
        json.dumps(
            {"n_roi": result["n_roi"], "n_patches": result["n_patches"], "output": str(output)}
        ),
        flush=True,
    )
    return result


def main(argv=None):
    ap = parser(__doc__)
    ap.add_argument("--validation-arrays", type=Path)
    ap.add_argument("--test-arrays", type=Path)
    args = ap.parse_args(argv)
    cfg = load(args)
    for key in ("validation_arrays", "test_arrays"):
        value = getattr(args, key)
        if value:
            cfg["paths"][key] = str(value)
    summarize(cfg)


if __name__ == "__main__":
    main()
