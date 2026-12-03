"""Leave-source-out (LSO) reconstruction: target-free estimates of source utility (paper, Eq. 6).

For each candidate source i and each other observed source j, LSO treats x_j as a
pseudo-target and measures how much including i changes its reconstruction:

    D_ij = l(G(X_{S\\{j}}, j), x_j) - l(G(X_{S\\{i,j}}, j), x_j)
    U_hat_i = median_{j != i} D_ij

U_hat_i > 0 predicts that deleting i helps. No held-out target or clean
counterfactual is used. Each pseudo-target j needs G(X_{S\\{j}}, j) once and
G(X_{S\\{i,j}}, j) for every i != j: K + K(K-1) = K^2 forwards in total.
Requires K >= 3 (with K = 2, S\\{i,j} is empty).
"""
from __future__ import annotations

from typing import Callable, Hashable, Mapping

import numpy as np

from .intervention import Loss, SubsetGenerator
from .metrics import brain_support, ssim_loss


def pseudo_target_effects(G: SubsetGenerator, sources: Mapping[Hashable, np.ndarray], loss: Loss = ssim_loss,
                          support: Callable[[np.ndarray], np.ndarray] | None = brain_support
                          ) -> dict[Hashable, dict[Hashable, float]]:
    """D[i][j] for all ordered pairs i != j of observed sources."""
    roles = list(sources)
    if len(roles) < 3:
        raise ValueError("LSO needs at least three observed sources")

    def score(pred, ref):
        if support is None:
            return float(loss(pred, ref))
        return float(loss(pred, ref, support(ref)))

    D: dict[Hashable, dict[Hashable, float]] = {i: {} for i in roles}
    for j in roles:
        ref = sources[j]
        with_all = {k: v for k, v in sources.items() if k != j}
        L_with = score(G(with_all, j), ref)
        for i in roles:
            if i == j:
                continue
            without_i = {k: v for k, v in with_all.items() if k != i}
            D[i][j] = L_with - score(G(without_i, j), ref)
    return D


def lso_scores(G: SubsetGenerator, sources: Mapping[Hashable, np.ndarray], loss: Loss = ssim_loss,
               support: Callable[[np.ndarray], np.ndarray] | None = brain_support,
               aggregate: Callable[[np.ndarray], float] = np.median) -> dict[Hashable, float]:
    """U_hat_i for every observed source (median over pseudo-targets by default)."""
    D = pseudo_target_effects(G, sources, loss, support)
    return {i: float(aggregate(np.asarray(list(D[i].values())))) for i in D}
