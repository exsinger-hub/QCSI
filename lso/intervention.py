"""Signed interventional utility of sources for a frozen flexible-subset generator.

A *generator* is any callable ``G(sources, target) -> image`` where ``sources``
maps role names to images (only the retained roles are passed) and ``target``
names the role to reconstruct. A *loss* is any callable ``loss(pred, ref)``;
by default ``1 - brain SSIM``.

Sign convention (paper, Eq. 2): Delta_A = L_S - L_A and U_i = Delta_{S \\ {i}},
so a positive utility means deleting source ``i`` helps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Hashable, Mapping, Protocol

import numpy as np

from .lattice import Subset, leave_one_out, nonempty_subsets
from .metrics import ssim_loss

DELTA = 0.002  # indifference margin used throughout the paper


class SubsetGenerator(Protocol):
    def __call__(self, sources: Mapping[Hashable, np.ndarray], target: Hashable) -> np.ndarray: ...


Loss = Callable[[np.ndarray, np.ndarray], float]


def _restrict(sources: Mapping[Hashable, Any], keep: Subset) -> dict:
    return {k: sources[k] for k in sources if k in keep}


def action_losses(G: SubsetGenerator, sources: Mapping, target: Hashable, reference: np.ndarray,
                  loss: Loss = ssim_loss, actions: list[Subset] | None = None) -> dict[Subset, float]:
    """L_A = loss(G(X_A, t), y_t) for each retained subset A (default: the full lattice)."""
    actions = nonempty_subsets(sources) if actions is None else actions
    return {A: float(loss(G(_restrict(sources, A), target), reference)) for A in actions}


def signed_utilities(losses: Mapping[Subset, float], full: Subset) -> dict[Subset, float]:
    """Delta_A = L_S - L_A for every evaluated action A (keep-all has Delta = 0)."""
    return {A: losses[full] - L for A, L in losses.items()}


def leave_one_out_utility(G: SubsetGenerator, sources: Mapping, target: Hashable, reference: np.ndarray,
                          loss: Loss = ssim_loss) -> dict[Hashable, float]:
    """U_i = L_S - L_{S \\ {i}} for every available source (needs K >= 2)."""
    full = frozenset(sources)
    L_full = float(loss(G(dict(sources), target), reference))
    return {i: L_full - float(loss(G(_restrict(sources, leave_one_out(list(sources), i)), target), reference))
            for i in sources}


def classify(utility: float, delta: float = DELTA) -> str:
    """'harmful' (deletion helps by more than delta), 'useful', or 'indifferent'."""
    if utility > delta:
        return "harmful"
    if utility < -delta:
        return "useful"
    return "indifferent"


@dataclass(frozen=True)
class Decomposition:
    """Harm-information accounting for one corrupted source (Proposition 1)."""
    U: float  # signed utility of deleting the corrupted source
    H: float  # corruption harm: L_S^corr - L_S^clean (what perfect repair recovers)
    V: float  # clean information value: L_{S\\i} - L_S^clean (what deletion forgoes)

    @property
    def deletion_helps(self) -> bool:
        return self.H > self.V


def harm_information(G: SubsetGenerator, corrupted: Mapping, clean_source: np.ndarray, source: Hashable,
                     target: Hashable, reference: np.ndarray, loss: Loss = ssim_loss) -> Decomposition:
    """Return (U, H, V) with U = H - V exactly; ``clean_source`` replaces only ``source``."""
    clean = dict(corrupted)
    clean[source] = clean_source
    L_corr = float(loss(G(dict(corrupted), target), reference))
    L_clean = float(loss(G(clean, target), reference))
    L_del = float(loss(G(_restrict(corrupted, leave_one_out(list(corrupted), source)), target), reference))
    return Decomposition(U=L_corr - L_del, H=L_corr - L_clean, V=L_del - L_clean)
