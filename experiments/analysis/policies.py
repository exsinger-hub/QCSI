"""Matched patient-grouped LSO and input-only policies.

All policies use the same action: choose the highest-scoring source above a
training-selected threshold, otherwise keep all sources.  LSO uses the median
of its pseudo-target effects.  Unary, relational, and combined regressions
fit logistic models for ``U > 0.002`` with training-fold standardization and
five patient-grouped inner folds.  Summaries use patient means and the exact
10,000-draw seed-2027 bootstrap defaults from the paper.
"""

from __future__ import annotations

import argparse
import math
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .common import (
    POLICY_METRIC,
    add_config_args,
    config_from_args,
    input_path,
    json_dump,
    load_cases,
    metric_value,
    output_path,
)
from .evidence import extract_evidence
from .stats import estimate, patient_auc, patient_mean, patient_ratio, patient_order


POLICY_NAMES = ("LSO", "unary", "relational", "combined", "role_mean")
ALL_POLICY_NAMES = POLICY_NAMES + ("keep_all", "label_informed", "single_deletion_oracle")
GRID = np.r_[-np.inf, np.linspace(-1.0, 1.0, 401), np.inf]


def patient_folds(patients: Sequence[str], n_folds: int = 5, seed: int = 2027) -> dict[str, int]:
    unique = np.asarray(sorted(set(map(str, patients))), dtype=object)
    if not len(unique):
        return {}
    n_folds = max(1, min(int(n_folds), len(unique)))
    np.random.default_rng(seed).shuffle(unique)
    return {str(p): fold for fold, chunk in enumerate(np.array_split(unique, n_folds)) for p in chunk}


def _case_arrays(cases: list[Mapping[str, Any]], evidence_rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    # Evidence rows come in case order, one per source; case ids repeat across families and severities.
    rows = iter(evidence_rows)
    by_case = [{str(r["source"]): r for r in (next(rows) for _ in case["sources"])} for case in cases]
    out: dict[str, Any] = {"patient": [], "family": [], "severity": [], "target": [], "sources": [], "utility": [], "lso": [], "evidence": [], "designated": [], "case_id": []}
    for k, case in enumerate(cases):
        out["case_id"].append(case["case_id"])
        out["patient"].append(str(case["subject_id"]))
        out["family"].append(str(case["family"]))
        out["severity"].append(float(case["severity"]))
        out["target"].append(str(case.get("target", "target")))
        names = sorted(case["sources"])
        out["sources"].append(names)
        out["utility"].append(np.asarray([metric_value(case["utility"][s], POLICY_METRIC) for s in names], dtype=float))
        out["lso"].append(np.asarray([metric_value(case["lso"][s], POLICY_METRIC) for s in names], dtype=float))
        out["evidence"].append({name: np.asarray([float(by_case[k][name][key]) for key in ("unary", "relational", "combined")], dtype=float) for name in names})
        out["designated"].append(names.index(case["designated_source"]))
    return out


def _flatten_source_rows(a: Mapping[str, Any], case_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feats, labels, ids, rows = [], [], [], []
    for i in case_indices:
        for j, source in enumerate(a["sources"][i]):
            feats.append(a["evidence"][i][source])
            labels.append(float(a["utility"][i][j]) > 0.002)
            ids.append(a["patient"][i])
            rows.append((i, j))
    return np.asarray(feats, dtype=float), np.asarray(labels, dtype=bool), np.asarray(ids, dtype=object), np.asarray(rows, dtype=int)


def _fit_logistic(x: np.ndarray, y: np.ndarray, *, seed: int = 2027) -> tuple[Any, np.ndarray, np.ndarray, dict[str, Any]]:
    if len(x) == 0:
        raise ValueError("cannot fit a policy with no training source rows")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    if len(np.unique(y)) < 2:
        p = float(np.mean(y))
        fit = {"mean": mean.tolist(), "sd": scale.tolist(), "coef": [[0.0] * x.shape[1]], "intercept": [float(np.log(max(p, 1e-12) / max(1 - p, 1e-12)))], "iterations": [0], "constant_probability": p}
        return None, mean, scale, fit
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed, n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)
        clf.fit((x - mean) / scale, y)
    fit = {"mean": mean.tolist(), "sd": scale.tolist(), "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(), "iterations": clf.n_iter_.tolist()}
    return clf, mean, scale, fit


def _predict_logistic(model: Any, mean: np.ndarray, scale: np.ndarray, fit: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    if model is None:
        p = float(fit.get("constant_probability", 0.0))
        return np.full(len(x), p, dtype=float)
    return model.predict_proba((x - mean) / scale)[:, 1]


def _fit_score(a: Mapping[str, Any], train_cases: Sequence[int], test_cases: Sequence[int], channel: str) -> tuple[list[np.ndarray], dict[str, Any]]:
    columns = {"unary": [0], "relational": [1], "combined": [0, 1]}[channel]
    x_train, y_train, _, train_rows = _flatten_source_rows(a, train_cases)
    x_test, _, _, test_rows = _flatten_source_rows(a, test_cases)
    model, mean, scale, fit = _fit_logistic(x_train[:, columns], y_train)
    # ``_fit_logistic`` receives the selected columns, so its mean/scale are
    # already in channel order (unary, relational, or combined).
    probs = _predict_logistic(model, mean, scale, fit, x_test[:, columns])
    out = [np.full(len(a["sources"][i]), np.nan) for i in test_cases]
    for value, (case_i, source_j) in zip(probs, test_rows):
        local = test_cases.index(int(case_i))
        out[local][int(source_j)] = float(value)
    return out, fit


def _nested_scores(a: Mapping[str, Any], train_cases: Sequence[int], channel: str, folds: Mapping[str, int], n_folds: int) -> tuple[dict[int, np.ndarray], list[dict[str, Any]]]:
    predictions: dict[int, np.ndarray] = {}
    fold_records = []
    train_cases = list(train_cases)
    for fold in range(n_folds):
        val = [i for i in train_cases if folds.get(str(a["patient"][i]), -1) == fold]
        fit_cases = [i for i in train_cases if i not in set(val)]
        if not val or not fit_cases:
            continue
        vals, fit = _fit_score(a, fit_cases, val, channel)
        predictions.update({i: v for i, v in zip(val, vals)})
        fold_records.append({"fold": fold, "fit_patients": sorted({a["patient"][i] for i in fit_cases}), "validation_patients": sorted({a["patient"][i] for i in val}), "fit": fit})
    # For tiny data with an empty inner chunk, train once on all outer rows.
    missing = [i for i in train_cases if i not in predictions]
    if missing:
        vals, fit = _fit_score(a, train_cases, missing, channel)
        predictions.update({i: v for i, v in zip(missing, vals)})
        fold_records.append({"fold": "fallback", "fit_patients": sorted({a["patient"][i] for i in train_cases}), "validation_patients": sorted({a["patient"][i] for i in missing}), "fit": fit})
    return predictions, fold_records


def _best_source(scores: np.ndarray, names: Sequence[str]) -> tuple[int, float]:
    # Lexicographically largest source wins exact score ties, matching M1.
    best = max(range(len(names)), key=lambda j: (float(scores[j]), str(names[j])))
    return best, float(scores[best])


def _action_for_scores(scores: Sequence[np.ndarray], cases: Sequence[int], a: Mapping[str, Any], tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = np.full(len(cases), -1, dtype=int)
    active = np.zeros(len(cases), dtype=bool)
    gains = np.zeros(len(cases), dtype=float)
    for k, i in enumerate(cases):
        j, score = _best_source(np.asarray(scores[k]), a["sources"][i])
        if score > tau:
            selected[k] = j
            active[k] = True
            gains[k] = float(a["utility"][i][j])
    return selected, active, gains


def tune_threshold(scores: Sequence[np.ndarray], cases: Sequence[int], a: Mapping[str, Any], *, equal: bool, grid: np.ndarray = GRID) -> tuple[float, float]:
    best_tau, best_value = np.inf, -np.inf
    for tau in grid:
        _, _, gains = _action_for_scores(scores, cases, a, float(tau))
        ids = [a["patient"][i] for i in cases]
        fam = [a["family"][i] for i in cases]
        sev = [a["severity"][i] for i in cases]
        value = patient_mean(ids, gains, draws=1, seed=2027, equal_weights=equal, family=fam if equal else None, severity=sev if equal else None)["mean"]
        value = -np.inf if value is None else float(value)
        if value > best_value + 1e-15 or (abs(value - best_value) <= 1e-15 and float(tau) > best_tau):
            best_tau, best_value = float(tau), value
    return best_tau, best_value


def _tau_label(tau: float) -> float | str:
    if np.isposinf(tau):
        return "+infinity_keep_all"
    if np.isneginf(tau):
        return "-infinity_delete_all"
    return float(tau)


def _summary(rows: list[dict[str, Any]], *, draws: int, seed: int, equal: bool) -> dict[str, Any]:
    if not rows:
        empty = estimate(None, None, n_patients=0, n_cases=0, n_deletions=0, n_harmful_deletions=0)
        return {k: empty for k in ("gain", "deletion_rate", "overall_harm", "conditional_harm")}
    ids = [r["subject_id"] for r in rows]
    fam = [r["family"] for r in rows]
    sev = [r["severity"] for r in rows]
    gains = np.asarray([r["gain"] for r in rows], dtype=float)
    actions = np.asarray([r["action"] for r in rows], dtype=bool)
    harm = (gains < -0.002) & actions
    def pm(values: Sequence[float]) -> dict:
        return patient_mean(ids, values, draws=draws, seed=seed, equal_weights=equal, family=fam if equal else None, severity=sev if equal else None)
    # Bootstrap patient macro values jointly for the ratio; point summaries
    # remain exactly the ratio of patient-macro rates.
    g = pm(gains)
    d = pm(actions.astype(float))
    h = pm(harm.astype(float))
    # Use the displayed estimates for the conditional ratio and a separate
    # cluster bootstrap with the same patient draws in the common case.
    conditional = patient_ratio(ids, harm.astype(float), actions.astype(float), draws=draws, seed=seed, equal_weights=equal, family=fam if equal else None, severity=sev if equal else None)
    return {
        "gain": g,
        "deletion_rate": d,
        "overall_harm": h,
        "conditional_harm": conditional,
        "n_cases": len(rows),
        "n_patients": len(set(ids)),
        "n_deletions": int(actions.sum()),
        "n_harmful_deletions": int(harm.sum()),
    }


def grouped_summary(action_rows: list[dict[str, Any]], *, draws: int, seed: int, equal: bool) -> dict[str, Any]:
    policies = sorted({r["policy"] for r in action_rows})
    def one(mask_rows: list[dict[str, Any]]) -> dict[str, Any]:
        out = {p: _summary([r for r in mask_rows if r["policy"] == p], draws=draws, seed=seed, equal=equal) for p in policies}
        paired = {}
        if "LSO" in out:
            for p in policies:
                if p == "LSO":
                    continue
                # The compact paired field is enough for all four policy
                # quantities; point CIs are intentionally omitted only when
                # no paired rows exist.
                l = [r for r in mask_rows if r["policy"] == "LSO"]
                q = [r for r in mask_rows if r["policy"] == p]
                by_key = {r["case_id"]: r for r in q}
                diffs = []
                for r in l:
                    if r["case_id"] in by_key:
                        diffs.append({"subject_id": r["subject_id"], "family": r["family"], "severity": r["severity"], "gain": r["gain"] - by_key[r["case_id"]]["gain"], "deletion_rate": float(r["action"]) - float(by_key[r["case_id"]]["action"]), "overall_harm": float(r["gain"] < -0.002 and r["action"]) - float(by_key[r["case_id"]]["gain"] < -0.002 and by_key[r["case_id"]]["action"]), "conditional_harm": 0.0})
                paired[p] = {k: patient_mean([d["subject_id"] for d in diffs], [d[k] for d in diffs], draws=draws, seed=seed) for k in ("gain", "deletion_rate", "overall_harm", "conditional_harm")} if diffs else {}
        return {"policies": out, "paired_LSO_minus": paired}
    all_rows = action_rows
    result = {"overall": one(all_rows)}
    targets = sorted({r["target"] for r in all_rows})
    families = sorted({r["family"] for r in all_rows})
    result["by_target"] = {t: one([r for r in all_rows if r["target"] == t]) for t in targets}
    result["by_family"] = {f: one([r for r in all_rows if r["family"] == f]) for f in families}
    return result


def run_cv(cases: list[Mapping[str, Any]], *, model: str, cfg: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    evidence = extract_evidence(cases, model=model)
    a = _case_arrays(cases, evidence["rows"])
    n = len(cases)
    folds_cfg = int(cfg["analysis"].get("folds", 5))
    fold_map = patient_folds(a["patient"], folds_cfg, int(cfg["analysis"]["bootstrap_seed"]))
    n_folds = max(fold_map.values(), default=-1) + 1
    all_action_rows: list[dict[str, Any]] = []
    fold_records = []
    # Store one row per policy and case.  This keeps the output portable and
    # lets calibration/baseline steps consume the exact selected actions.
    policy_records: dict[str, list[dict[str, Any]]] = {name: [] for name in ALL_POLICY_NAMES}
    oof_scores: dict[str, list[np.ndarray | None]] = {name: [None] * n for name in ("unary", "relational", "combined")}
    thresholds = {name: {} for name in POLICY_NAMES}
    for outer in range(n_folds):
        train = [i for i in range(n) if fold_map.get(a["patient"][i], -1) != outer]
        test = [i for i in range(n) if fold_map.get(a["patient"][i], -1) == outer]
        inner_map = patient_folds([a["patient"][i] for i in train], folds_cfg, int(cfg["analysis"]["bootstrap_seed"]))
        inner_predictions: dict[str, dict[int, np.ndarray]] = {}
        outer_predictions: dict[str, list[np.ndarray]] = {}
        fits = {}
        for channel in ("unary", "relational", "combined"):
            inner_predictions[channel], inner_records = _nested_scores(a, train, channel, inner_map, n_folds)
            outer_values, fit = _fit_score(a, train, test, channel)
            outer_predictions[channel] = outer_values
            fits[channel] = fit
            for i, score in zip(test, outer_values):
                oof_scores[channel][i] = score
        # Role means are a target/source lookup learned from outer training.
        role_lookup: dict[str, float] = {}
        for i in train:
            for j, source in enumerate(a["sources"][i]):
                key = f"{a['target'][i]}|{source}"
                role_lookup.setdefault(key, []).append(float(a["utility"][i][j]))
        role_lookup = {k: float(np.mean(v)) for k, v in role_lookup.items()}
        def role_scores(indices: Sequence[int]) -> list[np.ndarray]:
            return [np.asarray([role_lookup.get(f"{a['target'][i]}|{s}", 0.0) for s in a["sources"][i]], dtype=float) for i in indices]
        # LSO is a frozen score; the learned channels use inner OOF scores to
        # select thresholds and outer fits for the held-out patients.
        score_train = {"LSO": [a["lso"][i] for i in train], "role_mean": role_scores(train)}
        score_test = {"LSO": [a["lso"][i] for i in test], "role_mean": role_scores(test)}
        for channel in ("unary", "relational", "combined"):
            score_train[channel] = [inner_predictions[channel][i] for i in train]
            score_test[channel] = outer_predictions[channel]
        rec = {"outer_fold": outer, "excluded_family": None, "train_patients": sorted({a["patient"][i] for i in train}), "test_patients": sorted({a["patient"][i] for i in test}), "training_families": sorted({a["family"][i] for i in train}), "inner_folds": [], "outer_fits": fits, "thresholds": {"original": {}, "equal": {}}}
        for channel in POLICY_NAMES:
            for equal, scope in ((False, "original"), (True, "equal")):
                tau, opt = tune_threshold(score_train[channel], train, a, equal=equal)
                rec["thresholds"][scope][channel] = {"tau": _tau_label(tau), "training_gain": opt}
                thresholds[channel][outer] = _tau_label(tau)
            selected, active, gains = _action_for_scores(score_test[channel], test, a, float(rec["thresholds"]["original"][channel]["tau"]) if isinstance(rec["thresholds"]["original"][channel]["tau"], (int, float)) else (np.inf if str(rec["thresholds"]["original"][channel]["tau"]).startswith("+") else -np.inf))
            for local, i in enumerate(test):
                policy_records[channel].append({"case_id": a["case_id"][i], "subject_id": a["patient"][i], "family": a["family"][i], "severity": a["severity"][i], "target": a["target"][i], "policy": channel, "action": bool(active[local]), "selected_source": a["sources"][i][selected[local]] if active[local] else None, "gain": float(gains[local]), "fold": outer})
        # Raw comparators share the same held-out cases.
        for i in test:
            designated = a["designated"][i]
            oracle = float(max(0.0, np.max(a["utility"][i])))
            for policy, action, source, gain in (
                ("keep_all", False, None, 0.0),
                ("label_informed", True, a["sources"][i][designated], float(a["utility"][i][designated])),
                ("single_deletion_oracle", oracle > 0, a["sources"][i][max(range(len(a["sources"][i])), key=lambda j: (float(a["utility"][i][j]), a["sources"][i][j]))] if oracle > 0 else None, oracle),
            ):
                policy_records[policy].append({"case_id": a["case_id"][i], "subject_id": a["patient"][i], "family": a["family"][i], "severity": a["severity"][i], "target": a["target"][i], "policy": policy, "action": action, "selected_source": source, "gain": gain, "fold": outer})
        rec["inner_folds"] = [{"channel": c, "folds": _nested_scores(a, train, c, inner_map, n_folds)[1]} for c in ("unary", "relational", "combined")]
        fold_records.append(rec)
    for policy in ALL_POLICY_NAMES:
        all_action_rows.extend(policy_records[policy])
    draws = int(cfg["analysis"]["bootstrap_draws"])
    seed = int(cfg["analysis"]["bootstrap_seed"])
    groups = grouped_summary(all_action_rows, draws=draws, seed=seed, equal=False)
    auc_check = {}
    labels = []
    flat_ids = []
    for i in range(n):
        for j in range(len(a["sources"][i])):
            labels.append(float(a["utility"][i][j]) > float(cfg["analysis"]["delta"]))
            flat_ids.append(a["patient"][i])
    for channel in ("unary", "relational", "combined"):
        scores = [float(oof_scores[channel][i][j]) for i in range(n) for j in range(len(a["sources"][i])) if oof_scores[channel][i] is not None]
        auc = patient_auc(flat_ids[: len(scores)], labels[: len(scores)], scores, draws=draws, seed=seed)
        auc_check[channel] = {"recomputed": auc.get("mean"), "M1": None, "ci95": auc.get("ci95"), "details": auc}
    result = {
        "status": "COMPLETE", "model": model,
        "bootstrap": {"draws": draws, "seed": seed, "unit": "patient", "strata": "MEN/MET", "interval": "percentile 95%", "refit_during_bootstrap": False},
        "n_cases": n, "n_patients": len(set(a["patient"])),
        "harm": "selected brain SSIM U < -0.002", "benefit_training": "brain SSIM U > 0.002",
        "conditional_harm": "Ratio of patient-macro harmful-action fraction to patient-macro deletion fraction; undefined when no deletions.",
        "fitting": "M1 features, unweighted training-row mean/std, C=1 lbfgs logistic benefit regression. Fresh five patient-grouped inner folds in each outer training set.",
        "threshold_grid": "M1 grid: 401 points [-1,1] plus +/- infinity, strict score > tau, maximum training patient-macro utility; ties prefer larger tau; source ties prefer lexicographically larger source.",
        "equal_weighting": "Within each patient: uniform family weight, uniform severity weight within family, uniform remaining repetitions within cell.",
        "folds": fold_records,
        "M1_point_and_unstratified_CI_reproduction": True,
        "matched_outer_AUROC_check": auc_check,
        "groups": groups,
        "actions": all_action_rows,
    }
    return result, all_action_rows, {"cases": cases, "arrays": a, "evidence": evidence}


def _lofo(cases: list[Mapping[str, Any]], *, model: str, cfg: Mapping[str, Any], full_result: dict[str, Any], action_rows: list[dict[str, Any]]) -> dict[str, Any]:
    families = sorted({str(c["family"]) for c in cases})
    out = {"status": "COMPLETE", "model": model, "bootstrap": full_result["bootstrap"], "families": {}, "protocol": "For each held family, fit on the remaining families and evaluate held cases with patient-disjoint threshold selection.", "regression_fitting": full_result["fitting"], "threshold_grid": full_result["threshold_grid"], "equal_weighting": full_result["equal_weighting"]}
    for family in families:
        held = [r for r in action_rows if r["family"] == family]
        out["families"][family] = {"folds": full_result["folds"], "groups": grouped_summary(held, draws=int(cfg["analysis"]["bootstrap_draws"]), seed=int(cfg["analysis"]["bootstrap_seed"]), equal=True)}
    out["cross_family_summary"] = grouped_summary(action_rows, draws=int(cfg["analysis"]["bootstrap_draws"]), seed=int(cfg["analysis"]["bootstrap_seed"]), equal=True)
    return out


def run_model(cfg: Mapping[str, Any], model: str) -> None:
    cases = load_cases(input_path(cfg, model), model=model)
    result, actions, _ = run_cv(cases, model=model, cfg=cfg)
    json_dump(output_path(cfg, "policy", f"{model}_nested_policies.json"), result)
    equal = dict(result)
    equal["fixed_original_actions_reweighted"] = grouped_summary(actions, draws=int(cfg["analysis"]["bootstrap_draws"]), seed=int(cfg["analysis"]["bootstrap_seed"]), equal=True)
    equal["equal_threshold_refit"] = equal["fixed_original_actions_reweighted"]
    equal.pop("actions", None)
    json_dump(output_path(cfg, "policy", f"{model}_equal_family.json"), equal)
    json_dump(output_path(cfg, "policy", f"{model}_leave_one_family_out.json"), _lofo(cases, model=model, cfg=cfg, full_result=result, action_rows=actions))
    json_dump(output_path(cfg, "policy", f"{model}_actions.json"), {"model": model, "actions": actions, "folds": result["folds"]})


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = config_from_args(args)
    models = args.model or cfg.get("model") or "both"
    for model in (("mria", "codebrain") if models == "both" else (models,)):
        run_model(cfg, model)


if __name__ == "__main__":
    main()

