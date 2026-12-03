"""Noise, smooth bias, and directional blur used by the augmentation check."""

import numpy as np


def _smooth_bias(h, w, rng, ctrl=4, amp=0.3):
    """A smooth low-frequency multiplicative bias field of shape (h, w).

    A small ``ctrl x ctrl`` random control grid bilinearly upsampled to the
    full slice, so the field varies smoothly in space (no high-freq edges).
    """
    coarse = rng.uniform(-1.0, 1.0, size=(ctrl, ctrl))
    ys = np.linspace(0, ctrl - 1, h)
    xs = np.linspace(0, ctrl - 1, w)
    y0 = np.floor(ys).astype(int)
    y1 = np.minimum(y0 + 1, ctrl - 1)
    x0 = np.floor(xs).astype(int)
    x1 = np.minimum(x0 + 1, ctrl - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = coarse[y0][:, x0] * (1.0 - wx) + coarse[y0][:, x1] * wx
    bot = coarse[y1][:, x0] * (1.0 - wx) + coarse[y1][:, x1] * wx
    field = top * (1.0 - wy) + bot * wy
    return (1.0 + amp * field).astype(np.float32)


def _motion_blur(a, rng, k):
    """Directional (horizontal or vertical) averaging over ``k`` pixels."""
    axis = int(rng.integers(0, 2))  # 0 -> rows (vertical), 1 -> cols (horizontal)
    pad = k // 2
    acc = np.zeros_like(a, dtype=np.float32)
    for off in range(-pad, pad + 1):
        acc += np.roll(a, off, axis=axis)
    return acc / float(k)


def corrupt_slice(a, rng, p=0.3):
    """With probability ``p`` apply one random corruption to a 2-D slice.

    The flag records whether the source was modified. Training deliberately
    does not clip or renormalize augmented sources.
    """
    a = a.astype(np.float32, copy=False)
    if rng.random() >= p:
        return a, False
    choice = int(rng.integers(0, 3))
    if choice == 0:  # additive Gaussian noise
        sigma = float(rng.uniform(0.01, 0.05))
        a = a + rng.normal(0.0, sigma, size=a.shape).astype(np.float32)
    elif choice == 1:  # smooth multiplicative bias field
        a = a * _smooth_bias(a.shape[0], a.shape[1], rng)
    else:  # motion blur
        k = int(rng.choice([3, 5, 7]))
        a = _motion_blur(a, rng, k)
    return a.astype(np.float32), True
