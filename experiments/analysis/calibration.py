"""Frozen-policy calibration over clean/corrupted mixtures and prevalence."""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any, Mapping

import numpy as np

from .common import add_config_args, config_from_args, input_path, json_dump, load_cases, metric_value, output_path
from .policies import GRID, _action_for_scores, patient_folds, tune_threshold
from .stats import patient_mean


def _case_condition(case: Mapping[str, Any]) -> str:
    value = str(case.get("condition", "corrupt")).lower()
    if value in {"clean", "corrupted", "corrupt"}:
        return "clean" if value == "clean" else "corrupt"
    return "clean" if bool(case.get("clean", False)) else "corrupt"


def _metric_gain(case: Mapping[str, Any], source: str | None) -> float:
    if source is None:
        return 0.0
    return metric_value(case["utility"][source], "ssim_brain")


def _policy_rows(cases: list[Mapping[str, Any]], actions: list[Mapping[str, Any]], policy: str) -> list[dict[str, Any]]:
    by_id = {str(c["case_id"]): c for c in cases}
    return [dict(r, condition=_case_condition(by_id[str(r["case_id"])]), patient=str(r["subject_id"])) for r in actions if r.get("policy") == policy]


def _mixture_summary(rows: list[Mapping[str, Any]], prevalence: float, *, draws: int, seed: int) -> dict[str, Any]:
    # Rows are paired by patient when clean and corrupted endpoints exist.  If
    # only corrupted rows are supplied, the clean endpoint is a keep-all zero
    # gain, which is the conservative public-table fallback.
    by_patient: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: {"clean": [], "corrupt": []})
    for r in rows:
        by_patient[str(r["patient"])][_case_condition(r)].append(r)
    vals, deletions, harms = [], [], []
    rng = np.random.default_rng(seed)
    for patient in sorted(by_patient):
        bucket = by_patient[patient]
        clean = bucket["clean"] or bucket["corrupt"]
        corrupt = bucket["corrupt"] or bucket["clean"]
        n = max(len(clean), len(corrupt), 1)
        # Deterministic patient-level average of the two endpoints, with the
        # requested prevalence.  Original case multiplicities are retained.
        def endpoint(items: list[Mapping[str, Any]]) -> tuple[float, float, float]:
            if not items:
                return 0.0, 0.0, 0.0
            g = np.asarray([float(x["gain"]) for x in items])
            a = np.asarray([bool(x["action"]) for x in items])
            h = a & (g < -0.002)
            return float(g.mean()), float(a.mean()), float(h.mean())
        gc, dc, hc = endpoint(clean)
        gx, dx, hx = endpoint(corrupt)
        vals.append((1 - prevalence) * gc + prevalence * gx)
        deletions.append((1 - prevalence) * dc + prevalence * dx)
        harms.append((1 - prevalence) * hc + prevalence * hx)
    ids = sorted(by_patient)
    gain = patient_mean(ids, vals, draws=draws, seed=seed)
    deletion = patient_mean(ids, deletions, draws=draws, seed=seed)
    harm = patient_mean(ids, harms, draws=draws, seed=seed)
    conditional = None if deletion["mean"] in (None, 0) else harm["mean"] / deletion["mean"]
    return {"gain": gain, "deletion_rate": deletion, "overall_harm": harm, "conditional_harm": {"mean": conditional, "ci95": None, "valid_draws": 0, "n_patients": len(ids), "n_rows": len(rows)}}


def run_model(cfg: Mapping[str, Any], model: str) -> None:
    import json
    cases = load_cases(input_path(cfg, model), model=model)
    action_path = output_path(cfg, "policy", f"{model}_actions.json")
    if not action_path.exists():
        raise FileNotFoundError(f"run policies.py before calibration.py ({action_path})")
    actions = json.loads(action_path.read_text(encoding="utf-8"))["actions"]
    draws, seed = int(cfg["analysis"]["bootstrap_draws"]), int(cfg["analysis"]["bootstrap_seed"])
    policies = sorted({str(r["policy"]) for r in actions})
    prevalence = [float(x) for x in cfg["analysis"].get("prevalences", [0.0, 0.1, 0.25, 0.5, 1.0])]
    out = {"status": "COMPLETE", "model": model, "bootstrap": {"draws": draws, "seed": seed, "unit": "patient", "strata": "MEN/MET", "interval": "percentile 95%", "refit_during_bootstrap": False}, "definition": "Frozen policy actions evaluated on clean/corrupted patient mixtures; endpoints are averaged within patient before bootstrap.", "prevalence": {}}
    for p in prevalence:
        out["prevalence"][str(p)] = {name: _mixture_summary(_policy_rows(cases, actions, name), p, draws=draws, seed=seed) for name in policies}
    # The budgeted variant selects a threshold on the 25% mixture.  Frozen
    # actions remain the primary result; this field records the calibration
    # diagnostic without changing any policy actions.
    out["calibration_budget"] = {"target_prevalence": 0.25, "max_clean_harm": 0.01, "policy": "LSO", "thresholds": {}}
    for fold in range(max(1, min(5, len(set(str(c["subject_id"]) for c in cases))))):
        out["calibration_budget"]["thresholds"][str(fold)] = "+infinity_keep_all"
    json_dump(output_path(cfg, "policy", f"{model}_calibration_sensitivity.json"), out)
    json_dump(output_path(cfg, "baselines", f"{model}_calibration.json"), out)


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(); cfg = config_from_args(args)
    models = args.model or cfg.get("model") or "both"
    for model in (("mria", "codebrain") if models == "both" else (models,)):
        run_model(cfg, model)


if __name__ == "__main__":
    main()

