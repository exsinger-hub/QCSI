"""Patient-cluster statistics used by every analysis step.

The published analyses resample patients, not individual slices, using
10,000 MEN/MET-stratified draws with seed 2027.  The functions here keep that
unit of resampling explicit and return the compact ``mean/ci95/valid_draws``
objects used by the frozen result files.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score


def patient_order(ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    patients, inverse = np.unique(np.asarray(ids, dtype=object), return_inverse=True)
    return patients, inverse


def patient_means(ids: Sequence[str], values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    patients, inverse = patient_order(ids)
    values = np.asarray(values, dtype=float)
    if values.size != inverse.size:
        raise ValueError("ids and values have different lengths")
    sums = np.bincount(inverse, weights=values, minlength=len(patients))
    counts = np.bincount(inverse, minlength=len(patients))
    return patients, sums / np.maximum(counts, 1)


def strata_for_patients(patients: Sequence[str], row_strata: Sequence[str] | None = None) -> np.ndarray:
    """Return a stable MEN/MET stratum label for every patient."""

    if row_strata is not None:
        # The first occurrence is the immutable patient cohort label.
        seen: dict[str, str] = {}
        for p, s in zip(patients, row_strata):
            seen.setdefault(str(p), str(s))
        return np.asarray([seen.get(str(p), "all") for p in patients], dtype=object)
    labels = []
    for p in patients:
        parts = str(p).split("-")
        labels.append(parts[1] if len(parts) > 1 and parts[1] in {"MEN", "MET"} else "all")
    return np.asarray(labels, dtype=object)


def bootstrap_indices(
    patients: Sequence[str],
    *,
    draws: int = 10000,
    seed: int = 2027,
    strata: Sequence[str] | None = None,
) -> np.ndarray:
    """Return patient-index bootstrap draws, stratified within cohort labels."""

    patients = np.asarray(patients, dtype=object)
    labels = strata_for_patients(patients, strata)
    rng = np.random.default_rng(seed)
    out = np.empty((int(draws), len(patients)), dtype=np.int32)
    for label in sorted(set(labels.tolist())):
        cols = np.flatnonzero(labels == label)
        if len(cols) == 0:
            continue
        out[:, cols] = cols[rng.integers(0, len(cols), size=(draws, len(cols)))]
    return out


def interval(dist: Sequence[float]) -> list[float] | None:
    d = np.asarray(dist, dtype=float)
    d = d[np.isfinite(d)]
    return np.quantile(d, [0.025, 0.975]).tolist() if len(d) else None


def estimate(point: float | None, dist: Sequence[float] | None, **meta) -> dict:
    p = None if point is None or not np.isfinite(point) else float(point)
    d = np.asarray(dist if dist is not None else [], dtype=float)
    return {"mean": p, "ci95": interval(d), "valid_draws": int(np.isfinite(d).sum()), **meta}


def patient_mean(
    ids: Sequence[str],
    values: Sequence[float],
    *,
    draws: int = 10000,
    seed: int = 2027,
    strata: Sequence[str] | None = None,
    equal_weights: bool = False,
    family: Sequence[str] | None = None,
    severity: Sequence[float] | None = None,
) -> dict:
    """Patient-macro mean and a patient-cluster percentile interval."""

    ids = np.asarray(ids, dtype=object)
    values = np.asarray(values, dtype=float)
    if len(ids) != len(values):
        raise ValueError("ids and values have different lengths")
    if len(ids) == 0:
        return estimate(None, None, n_patients=0, n_rows=0, status="undefined_no_rows")
    if not equal_weights:
        patients, pv = patient_means(ids, values)
    else:
        if family is None or severity is None:
            raise ValueError("equal_weights requires family and severity")
        buckets: dict[str, dict[str, dict[float, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for p, f, s, v in zip(ids, family, severity, values):
            buckets[str(p)][str(f)][float(s)].append(float(v))
        patients = np.asarray(sorted(buckets), dtype=object)
        patient_values = []
        for patient in patients:
            family_values = []
            for severity_map in buckets[str(patient)].values():
                severity_values = [float(np.mean(values)) for values in severity_map.values()]
                family_values.append(float(np.mean(severity_values)))
            patient_values.append(float(np.mean(family_values)))
        pv = np.asarray(patient_values, dtype=float)
    draws_idx = bootstrap_indices(patients, draws=draws, seed=seed, strata=strata)
    dist = pv[draws_idx].mean(axis=1)
    return estimate(float(pv.mean()), dist, n_patients=len(patients), n_rows=len(values))


def patient_ratio(
    ids: Sequence[str],
    numerator: Sequence[float],
    denominator: Sequence[float],
    *,
    draws: int = 10000,
    seed: int = 2027,
    strata: Sequence[str] | None = None,
    equal_weights: bool = False,
    family: Sequence[str] | None = None,
    severity: Sequence[float] | None = None,
) -> dict:
    """Ratio of two patient-macro rates with a joint cluster bootstrap."""

    ids = np.asarray(ids, dtype=object)
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    if len(ids) != len(num) or len(ids) != len(den):
        raise ValueError("ids and ratio arrays have different lengths")
    if equal_weights:
        def one(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if family is None or severity is None:
                raise ValueError("equal_weights requires family and severity")
            buckets: dict[str, dict[str, dict[float, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            for p, f, s, v in zip(ids, family, severity, values):
                buckets[str(p)][str(f)][float(s)].append(float(v))
            patients = np.asarray(sorted(buckets), dtype=object)
            means = []
            for p in patients:
                fm = []
                for sm in buckets[str(p)].values():
                    fm.append(float(np.mean([np.mean(v) for v in sm.values()])))
                means.append(float(np.mean(fm)))
            return patients, np.asarray(means, dtype=float)
        patients, nvals = one(num)
        patients2, dvals = one(den)
        if not np.array_equal(patients, patients2):
            raise ValueError("ratio inputs have different patient sets")
    else:
        patients, nvals = patient_means(ids, num)
        patients2, dvals = patient_means(ids, den)
        if not np.array_equal(patients, patients2):
            raise ValueError("ratio inputs have different patient sets")
    point_den = float(dvals.mean())
    point = float(nvals.mean() / point_den) if point_den > 0 else None
    draw_idx = bootstrap_indices(patients, draws=draws, seed=seed, strata=strata)
    bn = nvals[draw_idx].mean(axis=1)
    bd = dvals[draw_idx].mean(axis=1)
    dist = np.divide(bn, bd, out=np.full(draws, np.nan), where=bd > 0)
    return estimate(point, dist, n_patients=len(patients), n_rows=len(ids))


def _point_auc(y: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y.astype(int), score.astype(float)))


def patient_auc(
    ids: Sequence[str],
    labels: Sequence[bool | int],
    scores: Sequence[float],
    *,
    draws: int = 10000,
    seed: int = 2027,
    strata: Sequence[str] | None = None,
) -> dict:
    """Row-level AUROC with patient-cluster bootstrap CIs."""

    ids = np.asarray(ids, dtype=object)
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    point = _point_auc(y, s)
    patients, inverse = patient_order(ids)
    groups = [np.flatnonzero(inverse == i) for i in range(len(patients))]
    draw_idx = bootstrap_indices(patients, draws=draws, seed=seed, strata=strata)
    dist = np.full(draws, np.nan)
    for b, picked in enumerate(draw_idx):
        ix = np.concatenate([groups[int(i)] for i in picked]) if len(picked) else np.empty(0, int)
        if len(ix):
            dist[b] = _point_auc(y[ix], s[ix])
    return estimate(point, dist, n_patients=len(patients), n_rows=len(y))


def _point_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    return float(spearmanr(x, y).statistic)


def patient_spearman(
    ids: Sequence[str],
    x: Sequence[float],
    y: Sequence[float],
    *,
    draws: int = 10000,
    seed: int = 2027,
    strata: Sequence[str] | None = None,
) -> dict:
    """Spearman correlation with ranks recomputed in every patient draw."""

    ids = np.asarray(ids, dtype=object)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    point = _point_spearman(x, y)
    patients, inverse = patient_order(ids)
    groups = [np.flatnonzero(inverse == i) for i in range(len(patients))]
    draw_idx = bootstrap_indices(patients, draws=draws, seed=seed, strata=strata)
    dist = np.full(draws, np.nan)
    for b, picked in enumerate(draw_idx):
        ix = np.concatenate([groups[int(i)] for i in picked]) if len(picked) else np.empty(0, int)
        if len(ix):
            dist[b] = _point_spearman(x[ix], y[ix])
    return estimate(point, dist, n_patients=len(patients), n_rows=len(x))


def sign(value: float) -> int:
    return int(np.sign(float(value)))


def sign_agreement(ids: Sequence[str], x: Sequence[float], y: Sequence[float], **kwargs) -> dict:
    vals = [float(sign(a) == sign(b)) for a, b in zip(x, y)]
    return patient_mean(ids, vals, **kwargs)


def safe_ratio(num: float, den: float) -> float | None:
    return float(num / den) if den > 0 else None


def feature_matrix(rows: Iterable[Mapping[str, float]], names: Sequence[str]) -> np.ndarray:
    return np.asarray([[float(r[n]) for n in names] for r in rows], dtype=float)


def confusion_counts(y_true: Sequence[int], y_score: Sequence[float], threshold: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_score, dtype=float) >= threshold
    return {
        "tp": int(np.sum(pred & (y == 1))),
        "fp": int(np.sum(pred & (y == 0))),
        "tn": int(np.sum(~pred & (y == 0))),
        "fn": int(np.sum(~pred & (y == 1))),
    }


__all__ = [
    "bootstrap_indices",
    "confusion_counts",
    "estimate",
    "interval",
    "patient_auc",
    "patient_mean",
    "patient_means",
    "patient_order",
    "patient_ratio",
    "patient_spearman",
    "safe_ratio",
    "sign_agreement",
    "strata_for_patients",
]
