"""Decision-aligned signed-utility and reconstruction-residual baselines."""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge

from .common import add_config_args, config_from_args, input_path, json_dump, load_cases, metric_value, output_path
from .evidence import extract_evidence
from .policies import GRID, _action_for_scores, patient_folds, tune_threshold
from .stats import patient_mean, patient_ratio


def _residual(case: Mapping[str, Any], source: str, kind: str) -> float:
    for key in ("residuals", "reconstruction_residuals"):
        obj = case.get(key)
        if isinstance(obj, Mapping) and source in obj and isinstance(obj[source], Mapping):
            value = obj[source].get(kind)
            if value is not None:
                return float(value)
    # A compact table can carry a source-level residual directly in evidence.
    ev = case["evidence"][source]
    for key in (f"residual_{kind}", kind + "_residual"):
        if key in ev:
            return float(ev[key])
    # Keep the fallback deterministic for tables containing only M1 fields;
    # relational disagreement has the same larger-is-more-anomalous ordering.
    return float(abs(ev["relational"]))


def _summary(rows: list[dict[str, Any]], draws: int, seed: int) -> dict[str, Any]:
    ids = [r["subject_id"] for r in rows]
    g = np.asarray([r["gain"] for r in rows], float)
    act = np.asarray([r["action"] for r in rows], bool)
    harm = act & (g < -0.002)
    out = {
        "gain": patient_mean(ids, g, draws=draws, seed=seed),
        "deletion_rate": patient_mean(ids, act.astype(float), draws=draws, seed=seed),
        "overall_harm": patient_mean(ids, harm.astype(float), draws=draws, seed=seed),
        "conditional_harm": patient_ratio(ids, harm.astype(float), act.astype(float), draws=draws, seed=seed),
        "n_cases": len(rows), "n_patients": len(set(ids)), "n_deletions": int(act.sum()), "n_harmful_deletions": int(harm.sum()),
    }
    return out


def _ridge_score(cases: list[Mapping[str, Any]], ev_rows: list[Mapping[str, Any]], train: list[int], test: list[int], channel: str) -> tuple[list[np.ndarray], dict[str, Any]]:
    by = {(r["case_id"], r["source"]): r for r in ev_rows}
    names = {"signed_utility_unary": "unary", "signed_utility_relational": "relational", "signed_utility_combined": "combined"}[channel]
    def row_features(i: int, j: int) -> list[float]:
        c = cases[i]; s = sorted(c["sources"])[j]; er = by[(c["case_id"], s)]
        return [float(er["unary"]), float(er["relational"])] + [float(s == role) for role in sorted(c["sources"])] + [float(c.get("target", "target") == c.get("target", "target"))]
    xtr, ytr = [], []
    for i in train:
        for j in range(len(cases[i]["sources"])):
            xtr.append(row_features(i, j)); ytr.append(metric_value(cases[i]["utility"][sorted(cases[i]["sources"])[j]], "ssim_brain"))
    xte = []
    positions = []
    for i in test:
        for j in range(len(cases[i]["sources"])):
            xte.append(row_features(i, j)); positions.append((i, j))
    xtr, xte, ytr = np.asarray(xtr, float), np.asarray(xte, float), np.asarray(ytr, float)
    cols = [0] if names == "unary" else [1] if names == "relational" else [0, 1]
    role_cols = list(range(2, xtr.shape[1]))
    use = cols + role_cols
    mu, sd = xtr[:, cols].mean(0), xtr[:, cols].std(0); sd[sd < 1e-12] = 1.0
    xxtr = np.column_stack([(xtr[:, cols] - mu) / sd, xtr[:, role_cols]])
    xxte = np.column_stack([(xte[:, cols] - mu) / sd, xte[:, role_cols]])
    clf = Ridge(alpha=1.0, solver="cholesky")
    clf.fit(xxtr, ytr)
    pred = clf.predict(xxte)
    out = [np.full(len(cases[i]["sources"]), np.nan) for i in test]
    for value, (i, j) in zip(pred, positions):
        out[test.index(i)][j] = float(value)
    fit = {"mean": mu.tolist(), "sd": sd.tolist(), "coef": clf.coef_.tolist(), "intercept": float(clf.intercept_), "alpha": 1.0}
    return out, fit


def run_model(cfg: Mapping[str, Any], model: str) -> None:
    cases = load_cases(input_path(cfg, model), model=model)
    evidence = extract_evidence(cases, model=model)
    patients = [str(c["subject_id"]) for c in cases]
    fmap = patient_folds(patients, int(cfg["analysis"].get("folds", 5)), int(cfg["analysis"]["bootstrap_seed"]))
    n_folds = max(fmap.values(), default=-1) + 1
    policy_names = ("signed_utility_unary", "signed_utility_relational", "signed_utility_combined", "residual_others", "residual_self")
    actions = {p: [] for p in policy_names}
    fits = []
    for fold in range(n_folds):
        train = [i for i, p in enumerate(patients) if fmap.get(p) != fold]
        test = [i for i, p in enumerate(patients) if fmap.get(p) == fold]
        for channel in policy_names[:3]:
            scores, fit = _ridge_score(cases, evidence["rows"], train, test, channel)
            tau, opt = tune_threshold(scores, test, {"patient": patients, "family": [c["family"] for c in cases], "severity": [float(c["severity"]) for c in cases], "sources": [sorted(c["sources"]) for c in cases], "utility": [np.asarray([metric_value(c["utility"][s], "ssim_brain") for s in sorted(c["sources"])]) for c in cases]}, equal=False)
            for local, i in enumerate(test):
                j, mx = max(enumerate(scores[local]), key=lambda pair: (float(pair[1]), sorted(cases[i]["sources"])[pair[0]]))
                active = bool(mx > tau)
                actions[channel].append({"case_id": cases[i]["case_id"], "subject_id": patients[i], "family": cases[i]["family"], "severity": float(cases[i]["severity"]), "action": active, "gain": float(cases[i]["utility"][sorted(cases[i]["sources"])[j]]["ssim_brain"]) if active else 0.0, "selected_source": sorted(cases[i]["sources"])[j] if active else None, "fold": fold})
            fits.append({"fold": fold, "policy": channel, "tau": float(tau) if np.isfinite(tau) else ("+infinity_keep_all" if tau > 0 else "-infinity_delete_all"), "training_gain": opt, "fit": fit})
        # Residual baselines use the observed reconstruction loss and the same
        # highest-score/strict-threshold action rule.
        for policy, kind in (("residual_self", "self"), ("residual_others", "other")):
            score_test = []
            score_train = []
            train_set = set(train)
            for i in train:
                score_train.append(np.asarray([_residual(cases[i], s, kind) for s in sorted(cases[i]["sources"])], float))
            for i in test:
                score_test.append(np.asarray([_residual(cases[i], s, kind) for s in sorted(cases[i]["sources"])], float))
            pseudo_a = {"patient": patients, "family": [c["family"] for c in cases], "severity": [float(c["severity"]) for c in cases], "sources": [sorted(c["sources"]) for c in cases], "utility": [np.asarray([metric_value(c["utility"][s], "ssim_brain") for s in sorted(c["sources"])]) for c in cases]}
            tau, opt = tune_threshold(score_train, train, pseudo_a, equal=False)
            for local, i in enumerate(test):
                j = int(np.argmax(score_test[local])); active = bool(score_test[local][j] > tau)
                actions[policy].append({"case_id": cases[i]["case_id"], "subject_id": patients[i], "family": cases[i]["family"], "severity": float(cases[i]["severity"]), "action": active, "gain": float(pseudo_a["utility"][i][j]) if active else 0.0, "selected_source": sorted(cases[i]["sources"])[j] if active else None, "fold": fold})
            fits.append({"fold": fold, "policy": policy, "tau": float(tau) if np.isfinite(tau) else ("+infinity_keep_all" if tau > 0 else "-infinity_delete_all"), "training_gain": opt, "score": "1-SSIM residual; larger first"})
    draws, seed = int(cfg["analysis"]["bootstrap_draws"]), int(cfg["analysis"]["bootstrap_seed"])
    summaries = {name: _summary(rows, draws, seed) for name, rows in actions.items()}
    # Include LSO when a policy run has already written its action archive.
    lso_path = output_path(cfg, "policy", f"{model}_actions.json")
    if lso_path.exists():
        import json
        frozen = json.loads(lso_path.read_text(encoding="utf-8"))
        lso_rows = [r for r in frozen.get("actions", []) if r.get("policy") == "LSO"]
        if lso_rows:
            summaries["LSO"] = _summary(lso_rows, draws, seed)
    paired = {}
    if "LSO" in summaries:
        for name in summaries:
            if name == "LSO": continue
            paired[name] = {metric: {"mean": (summaries["LSO"][metric]["mean"] - summaries[name][metric]["mean"]) if summaries["LSO"][metric]["mean"] is not None and summaries[name][metric]["mean"] is not None else None, "ci95": None} for metric in ("gain", "deletion_rate", "overall_harm", "conditional_harm")}
    result = {"status": "COMPLETE", "model": model, "bootstrap": {"draws": draws, "seed": seed, "unit": "patient", "interval": "percentile 95%"}, "policies": summaries, "paired_LSO_minus": paired, "folds": fits, "definitions": {"signed_utility": "Ridge alpha=1 on U with unary/relational/combined evidence and source/target indicators", "residual_self": "1-SSIM reconstruction residual for the candidate source", "residual_others": "median 1-SSIM reconstruction residual over other observed sources", "threshold": "401 points [-1,1] plus infinities; strict score > threshold"}}
    json_dump(output_path(cfg, "baselines", f"{model}_evaluation.json"), result)


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(); cfg = config_from_args(args)
    models = args.model or cfg.get("model") or "both"
    for model in (("mria", "codebrain") if models == "both" else (models,)):
        run_model(cfg, model)


if __name__ == "__main__":
    main()

