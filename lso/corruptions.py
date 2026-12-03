"""Source corruptions used for the MRI testbeds (images in [0, 1]).

Visible families take a normalized severity s in {0.25, 0.5, 0.75, 1.0}
(s = 0 is the exact identity). Hidden families (subject swap, misregistration)
keep image statistics plausible and are detectable only relative to the other
sources. Results are deterministic given ``rng``.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import affine_transform

SEVERITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
GRIDS = {
    "noise": (0.0, 0.02, 0.03, 0.04, 0.05),     # additive Gaussian sigma
    "motion": (1, 3, 5, 7, 11),                 # directional blur length (px)
    "bias": (0.0, 0.15, 0.30, 0.45, 0.60),      # multiplicative bias-field amplitude
    "dropout": (0.0, 0.05, 0.10, 0.20, 0.40),   # fraction of zeroed pixels
}
VISIBLE = tuple(GRIDS)
HIDDEN = ("subject_swap", "misregistration")


def _level(severity: float) -> int:
    for i, s in enumerate(SEVERITIES):
        if abs(float(severity) - s) < 1e-9:
            return i
    raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")


def smooth_bias(h: int, w: int, rng: np.random.Generator, ctrl: int = 4, amp: float = 0.3) -> np.ndarray:
    """Low-frequency multiplicative field: a ctrl x ctrl random grid, bilinearly upsampled."""
    coarse = rng.uniform(-1.0, 1.0, size=(ctrl, ctrl))
    ys, xs = np.linspace(0, ctrl - 1, h), np.linspace(0, ctrl - 1, w)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, ctrl - 1), np.minimum(x0 + 1, ctrl - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = coarse[y0][:, x0] * (1 - wx) + coarse[y0][:, x1] * wx
    bot = coarse[y1][:, x0] * (1 - wx) + coarse[y1][:, x1] * wx
    return (1.0 + amp * (top * (1 - wy) + bot * wy)).astype(np.float32)


def motion_blur(a: np.ndarray, rng: np.random.Generator, k: int) -> np.ndarray:
    """Average over k pixels along a random axis (vertical or horizontal)."""
    axis = int(rng.integers(0, 2))
    acc = np.zeros_like(a, dtype=np.float32)
    for off in range(-(k // 2), k // 2 + 1):
        acc += np.roll(a, off, axis=axis)
    return acc / float(k)


def apply_visible(image: np.ndarray, family: str, severity: float,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply a visible corruption family at a normalized severity; output clipped to [0, 1]."""
    if family not in GRIDS:
        raise ValueError(f"unknown family {family!r}; choose from {VISIBLE}")
    a = np.asarray(image)
    dtype = a.dtype if np.issubdtype(a.dtype, np.floating) else np.float32
    a = a.astype(np.float32, copy=False)
    level = _level(severity)
    if level == 0:
        return a.astype(dtype, copy=True)
    rng = np.random.default_rng() if rng is None else rng
    p = GRIDS[family][level]
    if family == "noise":
        out = a + rng.normal(0.0, float(p), size=a.shape).astype(np.float32)
    elif family == "motion":
        out = motion_blur(a, rng, int(p))
    elif family == "bias":
        out = a * smooth_bias(a.shape[-2], a.shape[-1], rng, amp=float(p))
    else:
        out = a.copy()
        out[rng.random(a.shape) < float(p)] = 0.0
    return np.clip(out, 0.0, 1.0).astype(dtype)


def misregister(image: np.ndarray, shift_y: float, shift_x: float, angle_deg: float) -> np.ndarray:
    """Rigid in-plane shift (pixels) and rotation (degrees) about the image centre, linear interpolation."""
    a = np.asarray(image)
    dtype = a.dtype if np.issubdtype(a.dtype, np.floating) else np.float32
    t = np.deg2rad(float(angle_deg))
    inverse = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T
    center = (np.asarray(a.shape, dtype=np.float64) - 1.0) / 2.0
    offset = center - inverse @ (center + np.array([shift_y, shift_x], dtype=np.float64))
    out = affine_transform(a.astype(np.float32, copy=False), inverse, offset=offset, output_shape=a.shape,
                           order=1, mode="constant", cval=0.0, prefilter=False)
    return np.clip(out, 0.0, 1.0).astype(dtype, copy=False)


def subject_swap(image: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """Replace a source by the same contrast from a matched donor patient."""
    d = np.asarray(donor)
    if d.shape != np.shape(image):
        raise ValueError("donor shape must match the source")
    return d.astype(np.asarray(image).dtype if np.issubdtype(np.asarray(image).dtype, np.floating) else np.float32,
                    copy=True)
