from __future__ import annotations

from typing import Hashable, Mapping

import numpy as np
from scipy.ndimage import gaussian_filter

CONTRASTS = {"a": (1.0, 0.0), "b": (-1.0, 1.0), "c": (0.8, 0.1), "d": (-0.8, 0.9)}


def anatomy(size: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = gaussian_filter(rng.random((size, size)), 3)
    z = 0.1 + 0.8 * (z - z.min()) / (z.max() - z.min() + 1e-12)
    yy, xx = np.mgrid[:size, :size]
    disc = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (0.45 * size) ** 2
    return np.where(disc, z, 0.0)


def render(z: np.ndarray, role: Hashable) -> np.ndarray:
    gain, offset = CONTRASTS[role]
    return np.where(z > 0, np.clip(gain * z + offset, 0.0, 1.0), 0.0)


class ToyGenerator:

    def __call__(self, sources: Mapping[Hashable, np.ndarray], target: Hashable) -> np.ndarray:
        if not sources:
            raise ValueError("at least one source is required")
        xs = [np.asarray(x, dtype=np.float64) for x in sources.values()]
        support = np.mean([x > 0 for x in xs], axis=0) > 0.5
        estimates = [(x - CONTRASTS[r][1]) / CONTRASTS[r][0] for r, x in zip(sources, xs)]
        z = np.where(support, np.clip(np.mean(estimates, axis=0), 1e-3, 1.0), 0.0)
        return render(z, target)


def make_case(
    roles=("a", "b", "c"),
    target: str = "d",
    size: int = 64,
    seed: int = 0,
    acquisition_noise: float = 0.03,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    z = anatomy(size, seed)
    rng = np.random.default_rng(seed + 10_000)
    sources = {}
    for r in roles:
        x = render(z, r)
        sources[r] = np.where(z > 0, np.clip(x + rng.normal(0, acquisition_noise, x.shape), 1e-3, 1.0), 0.0)
    return sources, render(z, target)
