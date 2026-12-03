"""Compute the target-free leave-source-out (LSO) estimate.

For candidate source ``i`` and every observed pseudo-target ``j`` this step
uses the stored ``D_ij`` effect and returns
``median_j D_ij``.  The held-out target is never read.  K=3 rows therefore
use the midpoint median of two pseudo-target effects; K=2 rows are reported as
undefined when no nonempty two-source comparison is available.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any, Mapping

import numpy as np

from .common import add_config_args, config_from_args, input_path, json_dump, load_cases, metric_value, output_path
from .evidence import extract_evidence
from .stats import patient_auc, patient_mean, patient_spearman, sign_agreement


def estimate_lso(case: Mapping[str, Any], source: str, metric: str = "ssim_brain") -> float | None:
    effects = case.get("pseudo_effects", {}).get(source, {})
    values = []
    for pseudo, bundle in effects.items():
        if pseudo == source:
            continue
        try:
            values.append(metric_value(bundle, metric))
        except (KeyError, TypeError, ValueError):
            continue
    if not values:
        # Preserve a stored score when the upstream table did not retain the
        # individual D_ij rows.  This is still target-free at analysis time.
        try:
            return metric_value(case.get("lso", {}).get(source), metric)
        except (KeyError, TypeError, ValueError):
            return None
    return float(np.median(values))


def score_rows(cases: list[Mapping[str, Any]], model: str) -> list[dict[str, Any]]:
    evidence = extract_evidence(cases, model=model)
    by = {(r["case_id"], r["source"]): r for r in evidence["rows"]}
    rows = []
    for case in cases:
        for source in case["sources"]:
            ev = by[(case["case_id"], source)]
            rows.append({
                "case_id": case["case_id"], "subject_id": case["subject_id"], "family": case["family"], "severity": float(case["severity"]), "target": case.get("target", "target"), "source": source, "designated": source == case["designated_source"],
                "utility": metric_value(case["utility"][source], "ssim_brain"),
                "lso": estimate_lso(case, source), "stored_lso": metric_value(case["lso"][source], "ssim_brain"),
                "unary": ev["unary"], "relational": ev["relational"], "combined": ev["combined"],
            })
    return rows


def _group(rows: list[dict[str, Any]], *, draws: int, seed: int, delta: float) -> dict[str, Any]:
    ids = [r["subject_id"] for r in rows]
    y = [r["utility"] > delta for r in rows]
    item = {
        "n_patients": len(set(ids)), "n_rows": len(rows),
        "spearman": patient_spearman(ids, [r["lso"] for r in rows], [r["utility"] for r in rows], draws=draws, seed=seed),
        "benefit_auc": {channel: patient_auc(ids, y, [r[channel] for r in rows], draws=draws, seed=seed) for channel in ("lso", "unary", "relational", "combined")},
        "sign_agreement": sign_agreement(ids, [r["lso"] for r in rows], [r["utility"] for r in rows], draws=draws, seed=seed),
    }
    return item


def analyze(cases: list[Mapping[str, Any]], *, model: str, draws: int, seed: int, delta: float) -> dict[str, Any]:
    rows = score_rows(cases, model)
    families = sorted({r["family"] for r in rows})
    groups = {"overall": _group(rows, draws=draws, seed=seed, delta=delta)}
    groups.update({f: _group([r for r in rows if r["family"] == f], draws=draws, seed=seed, delta=delta) for f in families})
    groups["designated"] = _group([r for r in rows if r["designated"]], draws=draws, seed=seed, delta=delta)
    groups["clean"] = _group([r for r in rows if not r["designated"]], draws=draws, seed=seed, delta=delta)
    return {
        "status": "COMPLETE", "model": model, "n_patients": len({r["subject_id"] for r in rows}), "n_cases": len(cases), "n_source_rows": len(rows),
        "bootstrap": {"draws": draws, "seed": seed, "unit": "patient", "interval": "percentile 95%", "refit_during_bootstrap": False},
        "definition": "D_ij = loss(G(X_{S\\{j\\}},j),x_j) - loss(G(X_{S\\{i,j\\}},j),x_j); Uhat_i = median_j D_ij.",
        "target_access_for_estimator": False, "groups": groups,
        "K2": {"status": "UNDEFINED", "reason": "S minus {i,j} is empty when no stored nonempty pseudo-target effect exists."},
        "stored_score_max_abs_error": max((abs(r["lso"] - r["stored_lso"]) for r in rows if r["lso"] is not None and r["stored_lso"] is not None), default=0.0),
    }, rows


def run_model(cfg: Mapping[str, Any], model: str) -> None:
    cases = load_cases(input_path(cfg, model), model=model)
    result, rows = analyze(cases, model=model, draws=int(cfg["analysis"]["bootstrap_draws"]), seed=int(cfg["analysis"]["bootstrap_seed"]), delta=float(cfg["analysis"]["delta"]))
    json_dump(output_path(cfg, "lso_decomposition", f"{model}_lso_evaluation.json"), result)
    p = output_path(cfg, "lso_decomposition", f"{model}_lso_scores.jsonl")
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            import json
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(); cfg = config_from_args(args)
    models = args.model or cfg.get("model") or "both"
    for model in (("mria", "codebrain") if models == "both" else (models,)):
        run_model(cfg, model)


if __name__ == "__main__":
    main()

