"""A tiny analytic flexible-subset generator for demos and tests (no training, no data).

Each role r observes a shared latent anatomy z through a fixed contrast map
x_r = c_r(z). The generator inverts each available source back to z, averages
the estimates and renders the target contrast. A corrupted source therefore
spoils every reconstruction it takes part in, exactly the situation the paper
studies, while clean sources still carry information.
"""
from __future__ import annotations

from typing import Hashable, Mapping

import numpy as np
from scipy.ndimage import gaussian_filter

CONTRASTS = {"a": (1.0, 0.0), "b": (-1.0, 1.0), "c": (0.8, 0.1), "d": (-0.8, 0.9)}  # x = gain*z + offset


def anatomy(size: int = 64, seed: int = 0) -> np.ndarray:
    """A smooth random 'anatomy' in [0.1, 0.9] inside a disc (zero outside)."""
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
    """G(sources, target): average of per-source anatomy estimates, rendered in the target contrast."""

    def __call__(self, sources: Mapping[Hashable, np.ndarray], target: Hashable) -> np.ndarray:
        if not sources:
            raise ValueError("at least one source is required")
        xs = [np.asarray(x, dtype=np.float64) for x in sources.values()]
        support = np.mean([x > 0 for x in xs], axis=0) > 0.5  # strict majority of sources see anatomy
        estimates = [(x - CONTRASTS[r][1]) / CONTRASTS[r][0] for r, x in zip(sources, xs)]
        z = np.where(support, np.clip(np.mean(estimates, axis=0), 1e-3, 1.0), 0.0)
        return render(z, target)


def make_case(roles=("a", "b", "c"), target="d", size: int = 64, seed: int = 0,
              acquisition_noise: float = 0.03) -> tuple[dict, np.ndarray]:
    """Sources (each with its own acquisition noise) and the noise-free reference target.

    Independent acquisition noise is what makes a clean source informative here:
    averaging more sources reduces it, so deleting a source has a price V > 0.
    """
    z = anatomy(size, seed)
    rng = np.random.default_rng(seed + 10_000)
    sources = {}
    for r in roles:
        x = render(z, r)
        sources[r] = np.where(z > 0, np.clip(x + rng.normal(0, acquisition_noise, x.shape), 1e-3, 1.0), 0.0)
    return sources, render(z, target)
