"""Recompute the matched policy comparison (paper Table 4) from the released per-case arrays.

    python -m reproduce.lso_policies                 # both testbeds, compare with results/policy
    python -m reproduce.lso_policies --model mria --no-bootstrap

Input: data/percase/{mria,codebrain}_arrays.npz, one row per case (singly corrupted
K = 3 cases on 224 held-out patients; MRI-A pools seeds 21-23, CodeBrain uses position 0):

    patient, family, severity, target  (n,)        case descriptors
    source      (n, 3)  source roles, sorted by name
    designated  (n, 3)  True for the corrupted source
    utility     (n, 3)  U_i, brain-SSIM gain of deleting each source (uses the target)
    lso         (n, 3)  LSO estimate U_hat_i (target-free)
    features    (n, 3, 2)  input-only evidence [unary, relational]
    effects     (n, 3, 4)  pseudo-target effects D_ij (NaN on the diagonal / missing role)
    fold        (n,)    outer patient fold (0-4)

Every policy picks one source per case and deletes it when its score exceeds a threshold
selected on the training folds. Input-only policies are logistic regressions of the
evidence onto 1[U > 0.002], with thresholds chosen on fresh inner patient folds.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from lso.policy import apply_threshold, best_source, case_weights, patient_folds, select_threshold
from lso.stats import BOOTSTRAP_SEED, bootstrap_weights, brats_cohort, percentile_interval

ROOT = Path(__file__).resolve().parents[1]
INPUT_ONLY = ["unary", "relational", "combined", "role_mean"]
METRICS = ["gain", "deletion_rate", "overall_harm", "conditional_harm"]
LABELS = {"LSO": "LSO", "relational": "Relational", "combined": "Combined", "unary": "Unary",
          "role_mean": "Role mean", "keep_all": "Keep-all", "label_informed": "Label-informed",
          "single_deletion_oracle": "Single oracle"}


def fit_scores(a: dict, train: np.ndarray, test: np.ndarray) -> dict:
    """Input-only benefit scores for the test rows, fitted on the training rows."""
    x, u = a["features"], a["utility"]
    out = {}
    for name, cols in [("unary", [0]), ("relational", [1]), ("combined", [0, 1])]:
        tr = x[train][:, :, cols].reshape(-1, len(cols))
        te = x[test][:, :, cols].reshape(-1, len(cols))
        mu, sd = tr.mean(0), tr.std(0)
        sd[sd < 1e-12] = 1.0
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=BOOTSTRAP_SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            clf.fit((tr - mu) / sd, u[train].ravel() > 0.002)
        out[name] = clf.predict_proba((te - mu) / sd)[:, 1].reshape(-1, 3)
    # Training patient-macro mean utility of each (target role, source role) pair.
    pred = np.full((test.sum(), 3), np.nan)
    roles = sorted(set(a["source"].ravel()) | set(a["target"]))
    for role in roles:
        ix = train & (a["target"] == role)
        for src in roles:
            sel_tr = a["source"][ix] == src
            if not sel_tr.any():
                continue
            ids = np.repeat(a["patient"][ix], 3)[sel_tr.ravel()]
            _, pid = np.unique(ids, return_inverse=True)
            value = (np.bincount(pid, weights=a["utility"][ix][sel_tr]) / np.bincount(pid)).mean()
            pred[(a["target"][test, None] == role) & (a["source"][test] == src)] = value
    out["role_mean"] = pred
    return out


def nested_policies(a: dict) -> tuple[dict, dict]:
    """Outer five-fold evaluation; returns realized gains and delete flags per policy."""
    n = len(a["patient"])
    gains = {p: np.zeros(n) for p in ["LSO"] + INPUT_ONLY}
    acts = {p: np.zeros(n, bool) for p in ["LSO"] + INPUT_ONLY}
    for outer in range(5):
        train, test = a["fold"] != outer, a["fold"] == outer
        inner_map = patient_folds(sorted(set(a["patient"][train])))
        inner = np.array([inner_map.get(p, -1) for p in a["patient"]])
        nested = {p: np.full((n, 3), np.nan) for p in INPUT_ONLY}
        for fold in range(5):
            tr, va = train & (inner != fold), train & (inner == fold)
            for name, s in fit_scores(a, tr, va).items():
                nested[name][va] = s
        test_scores = fit_scores(a, train, test)
        for name in ["LSO"] + INPUT_ONLY:
            tr_score = a["lso"][train] if name == "LSO" else nested[name][train]
            te_score = a["lso"][test] if name == "LSO" else test_scores[name]
            tau, _ = select_threshold(tr_score, a["utility"][train], a["patient"][train])
            gains[name][test], acts[name][test] = apply_threshold(te_score, a["utility"][test], tau)
        print(f"  fold {outer + 1}/5 done", flush=True)
    gains["keep_all"], acts["keep_all"] = np.zeros(n), np.zeros(n, bool)
    gains["label_informed"], acts["label_informed"] = a["utility"][a["designated"]], np.ones(n, bool)
    oracle = np.maximum(a["utility"].max(1), 0)
    gains["single_deletion_oracle"], acts["single_deletion_oracle"] = oracle, oracle > 0
    return gains, acts


def summarize(a: dict, gains: dict, acts: dict, bootstrap: bool) -> dict:
    """Patient-macro estimates with MEN/MET-stratified patient bootstrap intervals."""
    pp, pid, w = case_weights(a["patient"])
    bw = bootstrap_weights(tuple(pp.tolist()), tuple(brats_cohort(p) for p in pp)) if bootstrap else None
    out = {}
    for name in gains:
        g, d = gains[name], acts[name]
        h = g < -0.002
        mat = np.stack([np.bincount(pid, weights=w * v, minlength=len(pp)) for v in (g, d, h)], axis=1)
        mat[:, 1:] = np.clip(mat[:, 1:], 0, 1)
        p = mat.mean(0)
        point = [p[0], p[1], p[2], p[2] / p[1] if p[1] > 0 else np.nan]
        res = {k: {"mean": float(v)} for k, v in zip(METRICS, point)}
        if bootstrap:
            dist = bw @ mat / len(pp)
            dist[:, 1:] = np.clip(dist[:, 1:], 0, 1)
            cond = np.divide(dist[:, 2], dist[:, 1], out=np.full(len(dist), np.nan), where=dist[:, 1] > 0)
            for k, col in zip(METRICS, [dist[:, 0], dist[:, 1], dist[:, 2], cond]):
                res[k]["ci95"] = percentile_interval(col)
        out[name] = res
    return out


def compare(ours: dict, reference: dict, tol: float = 1e-9) -> int:
    bad = 0
    for name, metrics in ours.items():
        for k, v in metrics.items():
            ref = reference[name][k]
            for field in ("mean", "ci95"):
                if field not in v:
                    continue
                x, y = np.asarray(v[field], float), np.asarray(ref[field] if ref[field] is not None else np.nan, float)
                if not np.allclose(x, y, atol=tol, rtol=0, equal_nan=True):
                    bad += 1
                    print(f"  MISMATCH {name}.{k}.{field}: {v[field]} vs {ref[field]}")
    return bad


def table(name: str, summary: dict) -> str:
    rows = [f"**{name}**", "", "| Policy | Gain (brain SSIM x1e3) | Delete % | Harm/del. % | Harm % |", "|---|---:|---:|---:|---:|"]
    for key in ["LSO", "relational", "combined", "unary", "label_informed", "single_deletion_oracle"]:
        s = summary[key]
        ch = s["conditional_harm"]["mean"]
        rows.append(f"| {LABELS[key]} | {1e3 * s['gain']['mean']:+.1f} | {100 * s['deletion_rate']['mean']:.1f} | "
                    f"{'n/a' if not np.isfinite(ch) else f'{100 * ch:.1f}'} | {100 * s['overall_harm']['mean']:.1f} |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["mria", "codebrain", "both"], default="both")
    ap.add_argument("--data", type=Path, default=ROOT / "data/percase")
    ap.add_argument("--no-bootstrap", action="store_true", help="point estimates only (faster)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/lso_policies.json")
    args = ap.parse_args()
    models = ["mria", "codebrain"] if args.model == "both" else [args.model]
    report, failures, tables = {}, 0, []
    for model in models:
        print(f"{model}: nested five-fold policies")
        a = dict(np.load(args.data / f"{model}_arrays.npz", allow_pickle=False))
        gains, acts = nested_policies(a)
        summary = summarize(a, gains, acts, bootstrap=not args.no_bootstrap)
        report[model] = summary
        tables.append(table({"mria": "MRI-A", "codebrain": "CodeBrain"}[model], summary))
        ref_path = ROOT / f"results/policy/{model}_nested_policies.json"
        reference = json.loads(ref_path.read_text())["groups"]["overall"]["policies"]
        n_bad = compare(summary, reference)
        failures += n_bad
        print(f"  {'matches' if n_bad == 0 else 'DIFFERS FROM'} {ref_path.relative_to(ROOT)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print("\n" + "\n\n".join(tables))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
