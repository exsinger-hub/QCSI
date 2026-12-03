"""IXI metrics, deterministic corruptions, and JSON data access."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy import ndimage as ndi
from .config import data_path

MODS = ("T1", "T2", "PD")
FAMILIES = (
    "noise",
    "bias",
    "motion",
    "swap",
    "misregistration",
    "dropout",
    "ghosting",
    "resolution",
)
SEVERITIES = (0.25, 0.5, 0.75, 1.0)
SEED = 2027


def stable_seed(*parts):
    return int(hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:8], 16)


def clean_json(x):
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean_json(x.tolist())
    if isinstance(x, np.generic):
        return clean_json(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean_json(obj), indent=2, sort_keys=True, allow_nan=False) + "\n")
    # Windows readers/indexers can briefly hold the destination without delete
    # sharing. Retry the atomic commit; do not discard completed output.
    for attempt in range(20):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1 * min(attempt + 1, 5))


def read(path):
    return json.loads(Path(path).read_text())


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(clean_json(row), allow_nan=False, separators=(",", ":")) + "\n")


def ssim_map(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    filt = lambda z: ndi.gaussian_filter(z, 1.5, truncate=5 / 1.5)
    ma, mb = filt(a), filt(b)
    va, vb = filt(a * a) - ma * ma, filt(b * b) - mb * mb
    cov = filt(a * b) - ma * mb
    return ((2 * ma * mb + 0.01**2) * (2 * cov + 0.03**2)) / (
        (ma * ma + mb * mb + 0.01**2) * (va + vb + 0.03**2)
    )


def metrics(a, b, mask):
    a = np.asarray(a).squeeze()
    b = np.asarray(b).squeeze()
    mask = mask.astype(bool)
    assert a.shape == b.shape == mask.shape and mask.any()
    assert np.isfinite(a).all() and np.isfinite(b).all()
    sm = ssim_map(a, b)
    se = (a.astype(np.float64) - b) ** 2
    return {
        "ssim_brain": float(sm[mask].mean()),
        "ssim_whole": float(sm.mean()),
        "psnr_brain": float(-10 * np.log10(max(se[mask].mean(), 1e-12))),
        "psnr_whole": float(-10 * np.log10(max(se.mean(), 1e-12))),
    }


def utility(action, keep):
    return {k: float(action[k] - keep[k]) for k in keep}


def unary_features(a):
    # MRI-A positive-intensity quantiles and gradient energy.
    a = np.asarray(a, dtype=np.float64)
    positive = a > 0
    values = a[positive]
    q = np.quantile(values, [0.1, 0.5, 0.9]) if values.size else np.zeros(3)
    dy, dx = np.gradient(a)
    return np.array([np.mean(dx * dx + dy * dy), *q, float(positive.mean())])


def largest(mask):
    labels, n = ndi.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def artifact_metrics(a):
    # Source-only foreground and background; no reference target or intervention label.
    fg = ndi.binary_fill_holes(largest(a > max(0.08, float(np.quantile(a, 0.80)) * 0.3)))
    bg = ~ndi.binary_dilation(fg, iterations=5)
    if fg.sum() < 100 or bg.sum() < 100:
        return {"snr": None, "ghost_ratio": None}
    mean = float(a[fg].mean())
    sd = float(a[bg].std())
    ghost = np.roll(fg, a.shape[0] // 2, axis=0) & bg
    other = bg & ~ghost
    return {
        "snr": mean / sd if sd > 1e-8 else None,
        "ghost_ratio": (
            abs(float(a[ghost].mean() - a[other].mean())) / max(mean, 1e-8)
            if ghost.sum() > 20 and other.sum() > 20
            else None
        ),
    }


def normalize(a):
    lo = float(a.min())
    hi = float(a.max())
    if not np.isfinite(a).all() or hi - lo <= 1e-8:
        raise ValueError("nonfinite/constant slice")
    return ((a - lo) / (hi - lo)).astype(np.float32)


def sample_indices(n, k=8):
    return np.unique(np.rint(np.linspace(0, n - 1, min(k, n))).astype(int)).tolist()


def corrupt(a, family, s, seed, mask, donor=None):
    rng = np.random.default_rng(seed)
    a = a.astype(np.float32)
    # Keep the two sign draws even for families that do not use them.
    h, w = a.shape
    sign = rng.choice([-1.0, 1.0], size=2)
    if family == "noise":
        b = a + rng.normal(0, 0.20 * s, a.shape)
    elif family == "bias":
        f = ndi.zoom(rng.normal(size=(4, 4)), (h / 4, w / 4), order=3)
        f -= f.mean()
        f /= max(abs(f).max(), 1e-8)
        b = a * np.exp(1.5 * s * f)
    elif family == "motion":
        moved = ndi.rotate(a, 12 * s * sign[0], reshape=False, order=1, mode="constant")
        moved = ndi.shift(moved, 12 * s * sign, order=1, mode="constant")
        base = np.fft.fft2(a)
        shift = np.fft.fft2(moved)
        lines = rng.permutation(h)[: max(1, round(h * s))]
        base[lines] = shift[lines]
        b = abs(np.fft.ifft2(base))
    elif family == "swap":
        if donor is None:
            raise ValueError("swap requires a train donor")
        b = (1 - s) * a + s * donor
    elif family == "misregistration":
        b = ndi.rotate(a, 15 * s * sign[0], reshape=False, order=1, mode="constant")
        b = ndi.shift(b, 16 * s * sign, order=1, mode="constant")
    elif family == "dropout":
        b = a.copy()
        yy, xx = np.where(mask)
        i = int(rng.integers(len(yy)))
        half = round(64 * np.sqrt(s))
        b[
            max(0, yy[i] - half) : min(h, yy[i] + half), max(0, xx[i] - half) : min(w, xx[i] + half)
        ] = 0
    elif family == "ghosting":
        b = a + 0.5 * s * np.roll(a, h // 2, axis=0)
    elif family == "resolution":
        n = round(h / (1 + 7 * s))
        smooth = ndi.gaussian_filter(a, max(h / n - 1, 0) / 2)
        low = ndi.zoom(smooth, (n / h, n / w), order=1)
        b = ndi.zoom(low, (h / n, w / n), order=1)
    else:
        raise ValueError(family)
    return np.clip(b, 0, 1).astype(np.float32)


def load_subject(cfg, subject):
    base = data_path(cfg, "prepared") / subject
    return (
        np.load(base / "images.npy", mmap_mode="r"),
        np.load(base / "masks.npy", mmap_mode="r"),
        read(base / "meta.json"),
    )


def subject_groups(cfg):
    rows = read(data_path(cfg, "eligible"))["subjects"]
    groups = {
        split: sorted([r for r in rows if r["split"] == split], key=lambda r: r["subject"])
        for split in ("train", "val", "test")
    }
    ids = [r["subject"] for group in groups.values() for r in group]
    if len(ids) != len(set(ids)):
        raise ValueError("A subject must occur in exactly one split")
    if not all(groups.values()):
        raise ValueError("Training, validation, and test sets must be nonempty")
    return groups


def rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
