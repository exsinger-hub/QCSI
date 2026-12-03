"""Masked achieved SNR and the original bounded amplitude search."""

import numpy as np


def snr(a, b, mask):
    a = np.asarray(a[mask], np.float64)
    b = np.asarray(b[mask], np.float64)
    v = np.mean((a - b) ** 2)
    return float(10 * np.log10(np.mean(a * a) / v)) if v > 0 else float("inf")


def match_snr(a, mask, target, corrupt):
    lo, hi = 0.0, 1.0
    worst = snr(a, corrupt(hi), mask)
    if worst > target + 0.1:
        return dict(
            reachable=False, sigma=None, achieved_snr_db=worst, reason="sigma_1_still_above_target"
        )
    for _ in range(40):
        mid = (lo + hi) / 2
        s = snr(a, corrupt(mid), mask)
        if abs(s - target) <= 0.01:
            return dict(reachable=True, sigma=mid, achieved_snr_db=s)
        if s > target:
            lo = mid
        else:
            hi = mid
    return dict(reachable=bool(abs(s - target) <= 0.1), sigma=mid, achieved_snr_db=s)
