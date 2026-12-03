"""Exact patient-cluster percentile bootstrap; no imputed observations."""

from functools import lru_cache
import numpy as np
from scipy.stats import spearmanr

BOOT = 10000
SEED = 2027


@lru_cache(maxsize=8)
def weights(n):
    ix = np.random.default_rng(SEED).integers(0, n, size=(BOOT, n))
    w = np.zeros((BOOT, n))
    np.add.at(w, (np.repeat(np.arange(BOOT), n), ix.ravel()), 1)
    return w


def ci(d):
    d = np.asarray(d)
    good = np.isfinite(d)
    return [float(x) for x in np.quantile(d[good], [0.025, 0.975])] if good.any() else None


def encode(ids):
    pp = sorted(set(ids))
    lookup = {p: i for i, p in enumerate(pp)}
    return pp, np.array([lookup[p] for p in ids])


def mean(ids, v):
    v = np.asarray(v, dtype=float)
    assert np.isfinite(v).all()
    pp, pid = encode(ids)
    n = np.bincount(pid)
    s = np.bincount(pid, weights=v)
    pv = s / n
    d = weights(len(pp)) @ pv / len(pp)
    return {"mean": float(pv.mean()), "ci95": ci(d), "n_patients": len(pp), "n_rows": len(v)}


def auc(ids, y, score):
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype=float)
    assert np.isfinite(score).all()
    pp, pid = encode(ids)
    pos = np.bincount(pid[y], minlength=len(pp)).astype(float)
    neg = np.bincount(pid[~y], minlength=len(pp)).astype(float)
    out = {
        "n_patients": len(pp),
        "n_rows": len(y),
        "n_positive": int(y.sum()),
        "n_negative": int((~y).sum()),
    }
    if not y.any() or y.all():
        return {**out, "auc": None, "ci95": None, "status": "undefined_single_class"}
    kernel = np.zeros((len(pp), len(pp)))
    ps = score[y]
    pi = pid[y]
    for j in range(len(pp)):
        ns = np.sort(score[(pid == j) & ~y])
        wins = (np.searchsorted(ns, ps, "left") + np.searchsorted(ns, ps, "right")) * 0.5
        kernel[:, j] = np.bincount(pi, weights=wins, minlength=len(pp))
    w = weights(len(pp))
    den = (w @ pos) * (w @ neg)
    dist = np.divide(
        np.sum((w @ kernel) * w, axis=1), den, out=np.full(BOOT, np.nan), where=den > 0
    )
    return {
        **out,
        "auc": float(kernel.sum() / (pos.sum() * neg.sum())),
        "ci95": ci(dist),
        "valid_draws": int(np.isfinite(dist).sum()),
    }


def rho(ids, x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    pp, pid = encode(ids)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {
            "rho": None,
            "ci95": None,
            "status": "undefined_constant",
            "n_rows": len(x),
            "n_patients": len(pp),
        }
    out = {"rho": float(spearmanr(x, y).statistic), "n_rows": len(x), "n_patients": len(pp)}
    return {**out, "ci_status": "point_only; means and AUROCs have patient-bootstrap CIs"}


def self_test():
    rng = np.random.default_rng(17)
    ids = np.repeat(["a", "b", "c", "d"], 5)
    x = np.round(rng.normal(size=20), 1)
    y = np.tile([0, 1], 10)
    brute = np.mean(
        (x[y == 1, None] > x[y == 0]).astype(float) + 0.5 * (x[y == 1, None] == x[y == 0])
    )
    z = auc(ids, y, x)
    assert abs(z["auc"] - brute) < 1e-12
    v = rng.normal(size=20)
    m = mean(ids, v)
    assert abs(m["mean"] - v.mean()) < 1e-12
    assert np.all(weights(4).sum(1) == 4)
    return {
        "auc_matches_explicit_pairs": True,
        "patient_mean_matches_balanced_mean": True,
        "bootstrap_draws": BOOT,
        "seed": SEED,
    }


def configure(cfg):
    global BOOT, SEED
    BOOT = cfg["statistics"]["draws"]
    SEED = cfg["statistics"]["seed"]
    weights.cache_clear()
