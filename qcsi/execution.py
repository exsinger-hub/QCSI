from __future__ import annotations

from typing import Hashable, Mapping, Sequence

import numpy as np

from .lattice import Subset, SubsetGenerator


def physical_regenerate(
    G: SubsetGenerator,
    sources: Mapping[Hashable, np.ndarray],
    retained: Subset,
    target: Hashable,
) -> np.ndarray:
    if not retained:
        raise ValueError("retained subset A must be non-empty")
    sub_sources = {r: sources[r] for r in retained}
    return np.asarray(G(sub_sources, target), dtype=np.float64)


def matched_soft_weights(
    pred_losses: Mapping[Subset, float],
    roles: Sequence[Hashable],
    temperature: float = 1.0,
) -> tuple[dict[Subset, float], dict[Hashable, float]]:
    if temperature <= 0:
        raise ValueError("temperature T must be positive")
    subsets = list(pred_losses.keys())
    logits = np.asarray([-float(pred_losses[A]) / temperature for A in subsets], dtype=np.float64)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()

    pi = {A: float(p) for A, p in zip(subsets, probs)}
    w = {r: float(sum(p for A, p in pi.items() if r in A)) for r in roles}
    return pi, w


def hemis_aggregate_numpy(
    features_by_role: Mapping[Hashable, np.ndarray],
    weights_by_role: Mapping[Hashable, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    roles = list(features_by_role.keys())
    if not roles:
        raise ValueError("features_by_role must be non-empty")
    feats = np.stack([np.asarray(features_by_role[r], dtype=np.float64) for r in roles], axis=0)
    if weights_by_role is None:
        w = np.ones(len(roles), dtype=np.float64)
    else:
        w = np.asarray([float(weights_by_role[r]) for r in roles], dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 0:
        raise ValueError("sum of weights must be positive")
    w_norm = (w / w_sum).reshape((-1,) + (1,) * (feats.ndim - 1))
    mu = np.sum(w_norm * feats, axis=0)
    var = np.sum(w_norm * (feats - mu) ** 2, axis=0)
    return mu, var
