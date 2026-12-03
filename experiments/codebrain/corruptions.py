"""Exact five-family slice corruptions and deterministic per-case seeds."""
from __future__ import annotations

import hashlib

import numpy as np

# Historical hash bytes are retained because changing them changes the experiment.
_SEED_NAMESPACE = bytes.fromhex("636f6465627261696e2d716373692d76317c")
GRIDS = {
    "noise": {0.25: 0.02, 0.5: 0.03, 0.75: 0.04, 1.0: 0.05},
    "motion": {0.25: 3, 0.5: 5, 0.75: 7, 1.0: 11},
    "bias": {0.25: 0.15, 0.5: 0.30, 0.75: 0.45, 1.0: 0.60},
    "ghost": {0.5: 12, 1.0: 24},
    "resolution": {0.5: 2, 1.0: 4},
}


def corruption_seed(case_id, source, family, severity):
    payload = _SEED_NAMESPACE + f"{case_id}|{source}|{family}|{float(severity):.8f}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _smooth_bias(height, width, rng, amplitude):
    coarse = rng.uniform(-1.0, 1.0, size=(4, 4))
    ys = np.linspace(0, 3, height)
    xs = np.linspace(0, 3, width)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, 3), np.minimum(x0 + 1, 3)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = coarse[y0][:, x0] * (1.0 - wx) + coarse[y0][:, x1] * wx
    bottom = coarse[y1][:, x0] * (1.0 - wx) + coarse[y1][:, x1] * wx
    field = top * (1.0 - wy) + bottom * wy
    return (1.0 + amplitude * field).astype(np.float32)


def apply_corruption(image, family, severity, rng):
    array = np.asarray(image, dtype=np.float32)
    if abs(float(severity)) < 1e-12:
        return array.copy()
    if family not in GRIDS or float(severity) not in GRIDS[family]:
        raise ValueError(f"unsupported corruption cell: {family}, {severity}")
    parameter = GRIDS[family][float(severity)]
    if family == "noise":
        output = array + rng.normal(0.0, float(parameter), size=array.shape).astype(np.float32)
    elif family == "motion":
        axis = int(rng.integers(0, 2))
        accumulator = np.zeros_like(array, dtype=np.float32)
        for offset in range(-(parameter // 2), parameter // 2 + 1):
            accumulator += np.roll(array, offset, axis=axis)
        output = accumulator / float(parameter)
    elif family == "bias":
        output = array * _smooth_bias(*array.shape, rng, float(parameter))
    elif family == "ghost":
        output = 0.72 * array + 0.28 * np.roll(array, int(parameter), axis=0)
    else:
        factor = int(parameter)
        up = np.repeat(np.repeat(array[::factor, ::factor], factor, 0), factor, 1)
        output = np.zeros_like(array)
        output[:up.shape[0], :up.shape[1]] = up[:array.shape[0], :array.shape[1]]
    return np.clip(output, 0.0, 1.0).astype(np.float32)


def corrupt_sources(clean, case_id, family, severity, position):
    if not 0 <= position < len(clean):
        raise ValueError("position is outside the ordered source set")
    sources = {name: np.asarray(array, dtype=np.float32).copy() for name, array in clean.items()}
    designated = list(sources)[position]
    seed = corruption_seed(case_id, designated, family, severity)
    sources[designated] = apply_corruption(sources[designated], family, severity, np.random.default_rng(seed))
    return sources, {"intervention_arm": "corrupted_keep", "bad_source": designated,
                     "corruption_family": family, "corruption_severity": float(severity),
                     "corruption_seed": seed}
