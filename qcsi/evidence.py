from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Mapping, Sequence

import numpy as np

from .lattice import SubsetGenerator
from .metrics import ssim_loss


MAD_SCALE = 1.4826


def unary_features(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("unary_features expects a finite 2-D image")
    fg = a > 0
    q = np.quantile(a[fg], [0.1, 0.5, 0.9]) if fg.any() else np.zeros(3)
    gy, gx = np.gradient(a)
    g_i = float(np.mean(gy * gy + gx * gx))
    rho_i = float(fg.mean())
    return np.asarray([g_i, *q.tolist(), rho_i], dtype=np.float64)


def fit_unary_reference(
    clean_by_role: Mapping[Hashable, Sequence[np.ndarray]],
    eps: float = 1e-6,
) -> dict[Hashable, dict[str, np.ndarray]]:
    ref: dict[Hashable, dict[str, np.ndarray]] = {}
    for role, feats in clean_by_role.items():
        m = np.stack([np.asarray(f, dtype=np.float64) for f in feats])
        if m.ndim != 2 or len(m) < 2:
            raise ValueError(f"need at least two clean feature vectors for role {role!r}")
        ref[role] = {"mean": m.mean(0), "std": np.maximum(m.std(0), eps)}
    return ref


def unary_score(image: np.ndarray, reference: Mapping[str, np.ndarray]) -> float:
    f = unary_features(image)
    return float(np.linalg.norm((f - np.asarray(reference["mean"])) / np.asarray(reference["std"])))


@dataclass(frozen=True)
class RelationalReference:
    median: float
    mad: float
    eps: float = 1e-6

    def standardize(self, d_i: float) -> float:
        denom = max(MAD_SCALE * self.mad, self.eps)
        return float((d_i - self.median) / denom)


@dataclass(frozen=True)
class DualChannelEvidence:
    roles: tuple[Hashable, ...]
    unary: dict[Hashable, float]
    raw_relational: dict[Hashable, float]
    relational: dict[Hashable, float]
    cardinality: int

    def as_matrix(self) -> np.ndarray:
        active = 1.0 if self.cardinality >= 3 else 0.0
        return np.asarray(
            [[self.unary[r], active * self.relational[r]] for r in self.roles],
            dtype=np.float64,
        )


def target_space_disagreement(
    G: SubsetGenerator,
    sources: Mapping[Hashable, np.ndarray],
    target: Hashable,
) -> dict[Hashable, float]:
    roles = sorted(sources.keys(), key=str)
    if len(roles) < 2:
        raise ValueError("target_space_disagreement requires K >= 2 sources")
    singletons = {r: np.asarray(G({r: sources[r]}, target), dtype=np.float64) for r in roles}
    out: dict[Hashable, float] = {}
    for i in roles:
        diffs = [float(ssim_loss(singletons[i], singletons[j])) for j in roles if j != i]
        out[i] = float(np.median(diffs))
    return out


def fit_relational_reference(
    clean_d_values: Sequence[float],
    eps: float = 1e-6,
) -> RelationalReference:
    arr = np.asarray(clean_d_values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("clean_d_values must be non-empty and finite")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return RelationalReference(median=med, mad=mad, eps=eps)


def extract_dual_channel_evidence(
    G: SubsetGenerator,
    sources: Mapping[Hashable, np.ndarray],
    target: Hashable,
    unary_refs: Mapping[Hashable, Mapping],
    relational_ref: RelationalReference | None = None,
) -> DualChannelEvidence:
    roles = tuple(sorted(sources.keys(), key=str))
    K = len(roles)
    if K < 2:
        raise ValueError("QCSI evidence requires at least K = 2 sources")

    u = {r: unary_score(sources[r], unary_refs[r]) for r in roles}
    d = target_space_disagreement(G, sources, target)

    if K == 2 or relational_ref is None:
        c = {r: 0.0 for r in roles}
    else:
        c = {r: relational_ref.standardize(d[r]) for r in roles}

    return DualChannelEvidence(
        roles=roles,
        unary=u,
        raw_relational=d,
        relational=c,
        cardinality=K,
    )


__all__ = [
    "DualChannelEvidence",
    "MAD_SCALE",
    "RelationalReference",
    "extract_dual_channel_evidence",
    "fit_relational_reference",
    "fit_unary_reference",
    "target_space_disagreement",
    "unary_features",
    "unary_score",
]
