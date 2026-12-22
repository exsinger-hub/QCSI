from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 2027


@lru_cache(maxsize=64)
def bootstrap_weights(
    units: tuple,
    strata: tuple | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    labels = np.asarray(strata if strata is not None else ["all"] * len(units))
    w = np.zeros((draws, len(units)))
    for lab in sorted(set(labels.tolist())):
        col = np.flatnonzero(labels == lab)
        pick = col[rng.integers(0, len(col), size=(draws, len(col)))]
        np.add.at(w, (np.repeat(np.arange(draws), len(col)), pick.ravel()), 1)
    return w


def percentile_interval(dist: np.ndarray) -> list[float] | None:
    d = np.asarray(dist, dtype=float)
    ok = np.isfinite(d)
    return np.quantile(d[ok], [0.025, 0.975]).tolist() if ok.any() else None


def patient_mean(
    units: Sequence,
    values: Sequence[float],
    strata: Sequence | None = None,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    uu, inv = np.unique(np.asarray(units), return_inverse=True)
    a = np.asarray(values, dtype=float)
    if len(a) == 0:
        return dict(mean=None, ci95=None, n_units=0, n_rows=0)
    per_unit = np.bincount(inv, weights=a) / np.bincount(inv)
    w = bootstrap_weights(tuple(uu.tolist()), None if strata is None else tuple(strata), draws, seed)
    dist = w @ per_unit / len(uu)
    return dict(mean=float(per_unit.mean()), ci95=percentile_interval(dist), n_units=len(uu), n_rows=len(a))


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
