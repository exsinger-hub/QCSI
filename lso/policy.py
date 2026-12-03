"""Thresholded single-deletion policies and their evaluation (paper, Sec. 6).

A policy scores every available source of a case, deletes the highest-scoring
source if its score exceeds a threshold tau, and otherwise keeps all sources.
tau is chosen on training patients to maximize the patient-macro mean utility.

Arrays use one row per case and one column per source slot:
``scores`` and ``utility`` are (n_cases, K). Columns must be sorted by source
name, since a tie in the score goes to the lexicographically largest source.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .intervention import DELTA
from .stats import BOOTSTRAP_SEED

# Candidate thresholds: 401 points on [-1, 1] plus +/- infinity (keep-all / always delete).
THRESHOLD_GRID = np.r_[-np.inf, np.linspace(-1.0, 1.0, 401), np.inf]


def best_source(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column of the highest score per row (ties: the last column) and that score."""
    choice = scores.shape[1] - 1 - np.argmax(scores[:, ::-1], axis=1)
    return choice, scores[np.arange(len(scores)), choice]


def case_weights(patients: Sequence, family: Sequence | None = None, severity: Sequence | None = None,
                 equal: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row weights so that each patient sums to one.

    With ``equal=True`` the weight is uniform over families within a patient, then
    over severities within a family, then over the repetitions within a cell.
    Returns (unique patients, patient index per row, weights).
    """
    pp, pid = np.unique(np.asarray(patients), return_inverse=True)
    if not equal:
        return pp, pid, 1.0 / np.bincount(pid)[pid]
    _, fi = np.unique(family, return_inverse=True)
    _, si = np.unique(severity, return_inverse=True)
    nf, ns = fi.max() + 1, si.max() + 1
    pf = pid * nf + fi
    pfs = pf * ns + si
    counts = np.bincount(pfs)
    n_sev = np.bincount(np.unique(pfs) // ns)
    n_fam = np.bincount(np.unique(pf) // nf)
    return pp, pid, 1.0 / (n_fam[pid] * n_sev[pf] * counts[pfs])


def select_threshold(scores: np.ndarray, utility: np.ndarray, patients: Sequence,
                     family: Sequence | None = None, severity: Sequence | None = None,
                     equal: bool = False, grid: np.ndarray = THRESHOLD_GRID) -> tuple[float, float]:
    """tau maximizing the training patient-macro gain of 'delete best if score > tau'.

    Ties prefer the larger tau (fewer deletions). Returns (tau, training gain).
    """
    choice, top = best_source(scores)
    values = utility[np.arange(len(utility)), choice]
    pp, _, w = case_weights(patients, family, severity, equal)
    order = np.argsort(top, kind="stable")
    suffix = np.r_[np.cumsum((values * w)[order][::-1])[::-1], 0.0] / len(pp)
    objective = suffix[np.searchsorted(top[order], grid, side="right")]
    tau, opt = np.inf, -np.inf
    for t, v in zip(grid, objective):
        if v > opt + 1e-15 or (abs(v - opt) <= 1e-15 and t > tau):
            tau, opt = float(t), float(v)
    return tau, opt


def apply_threshold(scores: np.ndarray, utility: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Realized gain per case (utility of the deleted source, 0 when keeping all) and the delete flag."""
    choice, top = best_source(scores)
    act = top > tau
    return np.where(act, utility[np.arange(len(utility)), choice], 0.0), act


def patient_folds(patients: Sequence, n_folds: int = 5, seed: int = BOOTSTRAP_SEED) -> dict:
    """Patient -> fold, from a seeded shuffle of the sorted patient ids."""
    pp = np.array(sorted(set(patients)), dtype=object)
    np.random.default_rng(seed).shuffle(pp)
    return {p: f for f, chunk in enumerate(np.array_split(pp, n_folds)) for p in chunk}


def policy_outcomes(gain: np.ndarray, act: np.ndarray, patients: Sequence, delta: float = DELTA) -> dict:
    """Patient-macro gain, deletion rate, overall harm and harm per deletion (point estimates)."""
    pp, pid, w = case_weights(patients)
    harm = gain < -delta
    g, d, h = (np.bincount(pid, weights=w * v, minlength=len(pp)).mean() for v in (gain, act, harm))
    return dict(gain=float(g), deletion_rate=float(d), overall_harm=float(h),
                conditional_harm=float(h / d) if d > 0 else float("nan"))
