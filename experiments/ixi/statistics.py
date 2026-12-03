"""Patient-weighted bootstrap used by the original IXI endpoints."""

import warnings
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

DRAWS = 10000
SEED = 2027


def mean_ci(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"mean": None, "ci95": None, "patients": 0, "reason": "no finite patient outcomes"}
    rng = np.random.default_rng(SEED)
    sample = np.empty(DRAWS)
    for start in range(0, DRAWS, 500):
        idx = rng.integers(0, len(v), (min(500, DRAWS - start), len(v)))
        sample[start : start + len(idx)] = v[idx].mean(1)
    return {
        "mean": float(v.mean()),
        "ci95": np.quantile(sample, [0.025, 0.975]).tolist(),
        "patients": len(v),
    }


def grouped_mean(df, column):
    return mean_ci(df.groupby("subject")[column].mean().values)


def spearman_ci(df, x, y):
    pair = df.groupby("subject")[[x, y]].mean().dropna()
    v = pair.values
    if len(v) < 3 or np.ptp(v[:, 0]) == 0 or np.ptp(v[:, 1]) == 0:
        return {
            "rho": None,
            "ci95": None,
            "patients": len(v),
            "reason": "too few/nonvarying patient values",
        }
    estimate = float(spearmanr(v[:, 0], v[:, 1]).statistic)
    rng = np.random.default_rng(SEED)
    boot = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(DRAWS):
            b = v[rng.integers(0, len(v), len(v))]
            boot.append(float(spearmanr(b[:, 0], b[:, 1]).statistic))
    boot = np.asarray(boot)
    boot = boot[np.isfinite(boot)]
    return {
        "rho": estimate,
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist() if len(boot) else None,
        "patients": len(v),
        "valid_bootstrap_draws": len(boot),
    }


def auc_boot(y, score, patient):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    patient = np.asarray(patient)
    good = np.isfinite(score)
    y = y[good]
    score = score[good]
    patient = patient[good]
    if len(np.unique(y)) < 2:
        return {"auroc": None, "ci95": None, "reason": "one class"}, None
    _, codes = np.unique(patient, return_inverse=True)
    n = int(codes.max() + 1)
    count = np.bincount(codes)
    base_weight = 1 / count[codes]
    point = float(roc_auc_score(y, score, sample_weight=base_weight))
    order = np.argsort(score, kind="stable")
    sy = y[order]
    sc = score[order]
    cp = codes[order]
    bw = base_weight[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sc)) + 1]
    # Perfect ordering survives every non-degenerate patient-cluster resample.
    if point == 1.0 or point == 0.0:
        boot = np.full(DRAWS, point)
        # A perfect point estimate does not make one-class cluster resamples
        # evaluable. Preserve the same seeded patient draws and mark those null.
        has_pos = np.bincount(codes, weights=y, minlength=n) > 0
        has_neg = np.bincount(codes, weights=1 - y, minlength=n) > 0
        rng = np.random.default_rng(SEED)
        for start in range(0, DRAWS, 500):
            idx = rng.integers(n, size=(min(500, DRAWS - start), n))
            valid = has_pos[idx].any(axis=1) & has_neg[idx].any(axis=1)
            boot[start : start + len(idx)][~valid] = np.nan
    elif (
        all(
            np.all(
                np.equal(
                    np.sort(score[(patient == pid) & (y == 0)]),
                    np.sort(score[(patient == pid) & (y == 1)]),
                )
            )
            for pid in np.unique(patient)
            if np.sum((patient == pid) & (y == 0)) == np.sum((patient == pid) & (y == 1))
        )
        and point == 0.5
    ):
        # General path is retained unless each patient has BOTH balanced classes.
        balanced = all(
            np.sum((patient == pid) & (y == 0)) == np.sum((patient == pid) & (y == 1)) > 0
            for pid in np.unique(patient)
        )
        boot = np.full(DRAWS, 0.5) if balanced else None
    else:
        boot = None
    if boot is None:
        rng = np.random.default_rng(SEED)
        boot = np.empty(DRAWS)
        for j in range(DRAWS):
            multiplicity = np.bincount(rng.integers(n, size=n), minlength=n)
            w = multiplicity[cp] * bw
            pos = np.add.reduceat(w * sy, starts)
            neg = np.add.reduceat(w * (1 - sy), starts)
            den = pos.sum() * neg.sum()
            boot[j] = np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / den if den > 0 else np.nan
    finite = boot[np.isfinite(boot)]
    return {
        "auroc": point,
        "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
        "patients": n,
        "rows": len(y),
        "valid_bootstrap_draws": len(finite),
    }, boot


def paired_auc(df, label="injected"):
    u, bu = auc_boot(df[label], df.unary, df.subject)
    r, br = auc_boot(df[label], df.relational, df.subject)
    difference = None
    if bu is not None and br is not None:
        delta = br - bu
        delta = delta[np.isfinite(delta)]
        difference = {
            "mean": r["auroc"] - u["auroc"],
            "ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    return {"unary": u, "relational": r, "relational_minus_unary": difference}
