"""Retained-subset lattice of a case: every nonempty subset of the available sources."""
from __future__ import annotations

from itertools import combinations
from typing import Hashable, Iterable, Sequence

Subset = frozenset


def nonempty_subsets(sources: Iterable[Hashable]) -> list[Subset]:
    """All 2^K - 1 nonempty subsets of ``sources``, smallest first, in a stable order."""
    items = sorted(set(sources), key=str)
    if not items:
        raise ValueError("a case needs at least one source")
    return [frozenset(c) for k in range(1, len(items) + 1) for c in combinations(items, k)]


def leave_one_out(sources: Sequence[Hashable], source: Hashable) -> Subset:
    """The retained subset S \\ {i}."""
    remaining = frozenset(sources) - {source}
    if source not in sources or not remaining:
        raise ValueError(f"cannot delete {source!r} from {sorted(map(str, sources))}")
    return remaining


def deletion_actions(sources: Sequence[Hashable]) -> dict[Hashable, Subset]:
    """Single-source deletion actions {i: S \\ {i}} (needs K >= 2)."""
    return {s: leave_one_out(sources, s) for s in sources}
