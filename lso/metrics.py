"""Reconstruction metrics on a scoring support (e.g. the brain mask).

The SSIM map is the Gaussian-window SSIM of Wang et al. (2004) with sigma 1.5,
an 11-pixel window and data range 1; "brain SSIM" averages the map over the
support, "brain PSNR" uses the mean squared error over the support. These are
the definitions used for every MRI number in the paper.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

C1 = 0.01 ** 2
C2 = 0.03 ** 2


def _filter(x: np.ndarray) -> np.ndarray:
    return gaussian_filter(x, 1.5, truncate=5 / 1.5)


def ssim_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per-pixel SSIM of two 2-D images in [0, 1]."""
    p = np.asarray(pred, dtype=np.float64).squeeze()
    y = np.asarray(target, dtype=np.float64).squeeze()
    if p.shape != y.shape or p.ndim != 2:
        raise ValueError(f"expected two 2-D images of equal shape, got {p.shape} and {y.shape}")
    mp, my = _filter(p), _filter(y)
    vp, vy = _filter(p * p) - mp * mp, _filter(y * y) - my * my
    cov = _filter(p * y) - mp * my
    return ((2 * mp * my + C1) * (2 * cov + C2)) / ((mp * mp + my * my + C1) * (vp + vy + C2))


def reconstruction_metrics(pred: np.ndarray, target: np.ndarray, support: np.ndarray | None = None) -> dict:
    """SSIM and PSNR on the support and on the whole image."""
    p = np.asarray(pred, dtype=np.float64).squeeze()
    y = np.asarray(target, dtype=np.float64).squeeze()
    mask = np.ones(p.shape, bool) if support is None else np.asarray(support, bool).squeeze()
    if mask.shape != p.shape or not mask.any():
        raise ValueError("support must match the image and be nonempty")
    s = ssim_map(p, y)
    e = (p - y) ** 2
    return dict(
        ssim_brain=float(s[mask].mean()),
        ssim_whole=float(s.mean()),
        psnr_brain=float(-10 * np.log10(max(e[mask].mean(), 1e-12))),
        psnr_whole=float(-10 * np.log10(max(e.mean(), 1e-12))),
    )


def brain_support(target: np.ndarray) -> np.ndarray:
    """Default MRI scoring support: nonzero voxels of the reference image."""
    return np.asarray(target).squeeze() > 0


def ssim_loss(pred: np.ndarray, target: np.ndarray, support: np.ndarray | None = None) -> float:
    """Loss l = 1 - brain SSIM, so that a positive utility is a brain-SSIM gain."""
    return 1.0 - reconstruction_metrics(pred, target, support)["ssim_brain"]
