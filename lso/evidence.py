"""Input-only evidence: what a corruption *detector* sees (paper, Sec. 4).

Unary evidence looks at each source alone; relational evidence compares the
sources with each other through singleton reconstructions. Neither uses the
target. The paper shows that these signals detect corruption well but predict
deletion benefit poorly; LSO (``lso.estimator``) is the target-free alternative.
"""
from __future__ import annotations

from typing import Hashable, Mapping, Sequence

import numpy as np

from .intervention import SubsetGenerator
from .metrics import reconstruction_metrics


def unary_features(image: np.ndarray) -> np.ndarray:
    """[gradient energy, foreground 10/50/90% intensity quantiles, foreground fraction]."""
    a = np.asarray(image, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("unary features expect one finite 2-D image")
    fg = a > 0
    q = np.quantile(a[fg], [0.1, 0.5, 0.9]) if fg.any() else np.zeros(3)
    gy, gx = np.gradient(a)
    return np.asarray([float(np.mean(gy * gy + gx * gx)), *q.tolist(), float(fg.mean())])


def fit_unary_reference(clean_by_role: Mapping[Hashable, Sequence[np.ndarray]], eps: float = 1e-6) -> dict:
    """Per-role mean/std of unary features over clean training inputs."""
    ref = {}
    for role, feats in clean_by_role.items():
        m = np.stack([np.asarray(f, dtype=np.float64) for f in feats])
        if m.ndim != 2 or len(m) < 2:
            raise ValueError(f"need at least two clean feature vectors for {role!r}")
        ref[role] = dict(mean=m.mean(0), std=np.maximum(m.std(0), eps))
    return ref


def unary_score(image: np.ndarray, reference: Mapping) -> float:
    """Euclidean standardized distance of a source's unary features from clean statistics."""
    f = unary_features(image)
    return float(np.linalg.norm((f - np.asarray(reference["mean"])) / np.asarray(reference["std"])))


def relational_disagreement(G: SubsetGenerator, sources: Mapping[Hashable, np.ndarray]) -> dict[Hashable, float]:
    """Mean (1 - SSIM) between each source and its reconstructions from every other single source.

    High values mean a source disagrees with the rest of the set. With K = 2 this
    is symmetric and cannot tell which source is wrong (Proposition 2a).
    """
    roles = list(sources)
    out = {}
    for j in roles:
        ref = sources[j]
        scores = [1.0 - reconstruction_metrics(G({i: sources[i]}, j), ref, ref > 0)["ssim_brain"]
                  for i in roles if i != j]
        out[j] = float(np.mean(scores))
    return out


def robust_calibrate(score: float, clean_scores: Sequence[float]) -> float:
    """(score - median) / MAD against clean training scores (used for CodeBrain)."""
    c = np.asarray(clean_scores, dtype=np.float64)
    med = np.median(c)
    mad = max(np.median(np.abs(c - med)), 1e-12)
    return float((score - med) / mad)
