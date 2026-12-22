from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

C1 = 0.01 ** 2
C2 = 0.03 ** 2


def _filter(x: np.ndarray) -> np.ndarray:
    return gaussian_filter(x, 1.5, truncate=5 / 1.5)


def ssim_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    p = np.asarray(pred, dtype=np.float64).squeeze()
    y = np.asarray(target, dtype=np.float64).squeeze()
    if p.shape != y.shape or p.ndim != 2:
        raise ValueError(f"expected two 2-D images of equal shape, got {p.shape} and {y.shape}")
    mp, my = _filter(p), _filter(y)
    vp, vy = _filter(p * p) - mp * mp, _filter(y * y) - my * my
    cov = _filter(p * y) - mp * my
    return ((2 * mp * my + C1) * (2 * cov + C2)) / ((mp * mp + my * my + C1) * (vp + vy + C2))


def reconstruction_metrics(pred: np.ndarray, target: np.ndarray, support: np.ndarray | None = None) -> dict:
    p = np.asarray(pred, dtype=np.float64).squeeze()
    y = np.asarray(target, dtype=np.float64).squeeze()
    mask = np.ones(p.shape, bool) if support is None else np.asarray(support, bool).squeeze()
    if mask.shape != p.shape or not mask.any():
        raise ValueError("support must match the image and be nonempty")
    s = ssim_map(p, y)
    e = (p - y) ** 2
    return dict(
        ssim_support=float(s[mask].mean()),
        ssim_whole=float(s.mean()),
        psnr_support=float(-10.0 * np.log10(max(e[mask].mean(), 1e-12))),
        psnr_whole=float(-10.0 * np.log10(max(e.mean(), 1e-12))),
    )


def brain_support(target: np.ndarray) -> np.ndarray:
    return np.asarray(target).squeeze() > 0


def ssim_loss(pred: np.ndarray, target: np.ndarray, support: np.ndarray | None = None) -> float:
    return 1.0 - reconstruction_metrics(pred, target, support)["ssim_support"]
