from __future__ import annotations

from itertools import combinations
from typing import Hashable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from .metrics import ssim_loss

Subset = frozenset


class SubsetGenerator(Protocol):

    def __call__(self, sources: Mapping[Hashable, np.ndarray], target: Hashable) -> np.ndarray:
        ...


def nonempty_subsets(sources: Iterable[Hashable]) -> list[Subset]:
    items = sorted(set(sources), key=str)
    if not items:
        raise ValueError("a case needs at least one source")
    return [frozenset(c) for k in range(1, len(items) + 1) for c in combinations(items, k)]


def leave_one_out(sources: Sequence[Hashable], source: Hashable) -> Subset:
    remaining = frozenset(sources) - {source}
    if source not in sources or not remaining:
        raise ValueError(f"cannot delete {source!r} from {sorted(map(str, sources))}")
    return remaining


def deletion_actions(sources: Sequence[Hashable]) -> dict[Hashable, Subset]:
    return {s: leave_one_out(sources, s) for s in sources}


def action_losses(
    G: SubsetGenerator,
    sources: Mapping[Hashable, np.ndarray],
    target: Hashable,
    reference: np.ndarray,
) -> dict[Subset, float]:
    ref = np.asarray(reference, dtype=np.float64)
    return {
        A: float(ssim_loss(np.asarray(G({r: sources[r] for r in A}, target), dtype=np.float64), ref))
        for A in nonempty_subsets(sources)
    }
