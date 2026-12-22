from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Mapping, Sequence

import numpy as np

from .lattice import Subset


DEFAULT_DELTA = 0.002
DEFAULT_DELTA_GAIN = 0.005
DEFAULT_EPS_L = 0.002


@dataclass(frozen=True)
class FrozenThresholds:
    gamma_t: float
    tau_by_k: Mapping[int, float]
    guardrail_ceilings: Mapping[str, float] = field(default_factory=dict)
    delta: float = DEFAULT_DELTA
    delta_gain: float = DEFAULT_DELTA_GAIN
    eps_L: float = DEFAULT_EPS_L


@dataclass(frozen=True)
class CalibrationThresholds:
    alpha: float
    n_tests: int
    q_loss: float
    q_gain: float
    q_guardrails: Mapping[str, float] = field(default_factory=dict)
    q_loss_by_k: Mapping[int, float] = field(default_factory=dict)
    q_gain_by_k: Mapping[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class DecisionResult:
    selected: Subset | None
    action_type: str
    feasible_subsets: tuple[Subset, ...]
    beneficial_subsets: tuple[Subset, ...]
    upper_loss: dict[Subset, float]
    lower_gain: dict[Subset, float]


def _canonical_key(subset: Subset) -> tuple[int, tuple[str, ...]]:
    return (-len(subset), tuple(sorted(map(str, subset))))


def fit_frozen_thresholds(
    clean_keep_all_losses: Sequence[float],
    clean_losses_by_k: Mapping[int, Sequence[float]],
    clean_patients_by_k: Mapping[int, Sequence[Hashable]] | None = None,
    clean_guardrails: Mapping[str, Sequence[float]] | None = None,
    delta: float = DEFAULT_DELTA,
    delta_gain: float = DEFAULT_DELTA_GAIN,
    eps_L: float = DEFAULT_EPS_L,
) -> FrozenThresholds:
    keep_arr = np.asarray(clean_keep_all_losses, dtype=np.float64)
    if keep_arr.size == 0:
        raise ValueError("clean_keep_all_losses must be non-empty")
    gamma_t = float(np.quantile(keep_arr, 0.95))

    tau_by_k: dict[int, float] = {}
    for k, vals in clean_losses_by_k.items():
        arr = np.asarray(vals, dtype=np.float64)
        if clean_patients_by_k is not None and k in clean_patients_by_k:
            pats = np.asarray(clean_patients_by_k[k])
            uniq = np.unique(pats)
            pat_means = np.asarray([arr[pats == p].mean() for p in uniq], dtype=np.float64)
            tau_by_k[int(k)] = float(np.quantile(pat_means, 0.95))
        else:
            tau_by_k[int(k)] = float(np.quantile(arr, 0.95))

    g_ceilings: dict[str, float] = {}
    if clean_guardrails:
        for name, vals in clean_guardrails.items():
            g_ceilings[name] = float(np.quantile(np.asarray(vals, dtype=np.float64), 0.95))

    return FrozenThresholds(
        gamma_t=gamma_t,
        tau_by_k=tau_by_k,
        guardrail_ceilings=g_ceilings,
        delta=delta,
        delta_gain=delta_gain,
        eps_L=eps_L,
    )


def _conformal_quantile(residuals: np.ndarray, level: float) -> float:
    r = np.sort(np.asarray(residuals, dtype=np.float64))
    n = len(r)
    if n == 0:
        return float("inf")
    idx = int(np.ceil((n + 1) * level)) - 1
    idx = max(0, min(idx, n - 1))
    return float(r[idx])


class BonferroniCalibrator:

    def __init__(self, alpha: float = 0.10):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = float(alpha)

    def fit(
        self,
        patients: Sequence[Hashable],
        pred_losses: np.ndarray,
        true_losses: np.ndarray,
        pred_gains: np.ndarray,
        true_gains: np.ndarray,
        pred_guardrails: Mapping[str, np.ndarray] | None = None,
        true_guardrails: Mapping[str, np.ndarray] | None = None,
        action_cardinalities: Sequence[int] | None = None,
    ) -> CalibrationThresholds:
        pats = np.asarray(patients)
        uniq_pats = np.unique(pats)
        pred_L = np.asarray(pred_losses, dtype=np.float64)
        true_L = np.asarray(true_losses, dtype=np.float64)
        pred_D = np.asarray(pred_gains, dtype=np.float64)
        true_D = np.asarray(true_gains, dtype=np.float64)

        if pred_L.shape != true_L.shape or pred_D.shape != true_D.shape:
            raise ValueError("predicted and true calibration arrays must have matching shapes")

        n_actions = pred_L.shape[1]
        g_names = sorted(pred_guardrails.keys()) if pred_guardrails else []
        n_families = 2 + len(g_names)
        n_tests = n_actions * (1 + len(g_names))
        level = 1.0 - (self.alpha / n_families)

        res_L_case = np.max(true_L - pred_L, axis=1)
        res_D_case = np.max(pred_D - true_D, axis=1)

        pat_res_L = np.asarray([res_L_case[pats == p].mean() for p in uniq_pats], dtype=np.float64)
        pat_res_D = np.asarray([res_D_case[pats == p].mean() for p in uniq_pats], dtype=np.float64)

        q_loss = _conformal_quantile(pat_res_L, level)
        q_gain = _conformal_quantile(pat_res_D, level)

        q_loss_by_k: dict[int, float] = {}
        q_gain_by_k: dict[int, float] = {}
        if action_cardinalities is not None:
            cards = np.asarray(action_cardinalities, dtype=int)
            uniq_k = sorted(set(cards.tolist()))
            level_k = 1.0 - (self.alpha / (n_families * max(len(uniq_k), 1)))
            for k in uniq_k:
                cols = np.flatnonzero(cards == k)
                rL_k = np.max(true_L[:, cols] - pred_L[:, cols], axis=1)
                rD_k = np.max(pred_D[:, cols] - true_D[:, cols], axis=1)
                pL_k = np.asarray([rL_k[pats == p].mean() for p in uniq_pats], dtype=np.float64)
                pD_k = np.asarray([rD_k[pats == p].mean() for p in uniq_pats], dtype=np.float64)
                q_loss_by_k[k] = _conformal_quantile(pL_k, level_k)
                q_gain_by_k[k] = _conformal_quantile(pD_k, level_k)

        q_guardrails: dict[str, float] = {}
        if pred_guardrails and true_guardrails:
            for name in g_names:
                res_g = np.max(
                    np.asarray(true_guardrails[name], dtype=np.float64)
                    - np.asarray(pred_guardrails[name], dtype=np.float64),
                    axis=1,
                )
                pat_res_g = np.asarray([res_g[pats == p].mean() for p in uniq_pats], dtype=np.float64)
                q_guardrails[name] = _conformal_quantile(pat_res_g, level)

        return CalibrationThresholds(
            alpha=self.alpha,
            n_tests=n_tests,
            q_loss=q_loss,
            q_gain=q_gain,
            q_guardrails=q_guardrails,
            q_loss_by_k=q_loss_by_k,
            q_gain_by_k=q_gain_by_k,
        )


def certify_and_select(
    full_set: Subset,
    pred_losses: Mapping[Subset, float],
    frozen: FrozenThresholds,
    calib: CalibrationThresholds,
    pred_guardrails: Mapping[Subset, Mapping[str, float]] | None = None,
) -> DecisionResult:
    if full_set not in pred_losses:
        raise ValueError("pred_losses must include the keep-all set S")

    L_S = float(pred_losses[full_set])
    upper_loss: dict[Subset, float] = {}
    lower_gain: dict[Subset, float] = {}
    feasible: list[Subset] = []
    beneficial: list[Subset] = []

    for A, L_hat in pred_losses.items():
        qL = calib.q_loss_by_k.get(len(A), calib.q_loss)
        qD = calib.q_gain_by_k.get(len(A), calib.q_gain)
        U_A = float(L_hat) + qL
        Delta_hat = L_S - float(L_hat)
        B_A = Delta_hat - qD
        upper_loss[A] = U_A
        lower_gain[A] = B_A

        tau_k = frozen.tau_by_k.get(len(A), frozen.gamma_t)
        ok = (U_A <= frozen.gamma_t) and ((U_A - tau_k) <= 0.0)
        if ok and frozen.guardrail_ceilings:
            g_map = (pred_guardrails or {}).get(A, {})
            for g_name, g_ceil in frozen.guardrail_ceilings.items():
                if g_name in g_map:
                    U_g = float(g_map[g_name]) + calib.q_guardrails.get(g_name, 0.0)
                    if U_g > g_ceil:
                        ok = False
                        break
        if ok:
            feasible.append(A)
            if A != full_set and B_A > frozen.delta_gain:
                beneficial.append(A)

    feasible_t = tuple(sorted(feasible, key=_canonical_key))
    beneficial_t = tuple(sorted(beneficial, key=_canonical_key))

    if not feasible_t:
        return DecisionResult(None, "abstain", feasible_t, beneficial_t, upper_loss, lower_gain)

    if not beneficial_t:
        if full_set in feasible_t:
            return DecisionResult(full_set, "keep_all", feasible_t, beneficial_t, upper_loss, lower_gain)
        return DecisionResult(None, "abstain", feasible_t, beneficial_t, upper_loss, lower_gain)

    min_U = min(upper_loss[A] for A in beneficial_t)
    near_best = [A for A in beneficial_t if upper_loss[A] <= min_U + frozen.eps_L]
    chosen = min(near_best, key=_canonical_key)
    return DecisionResult(chosen, "drop", feasible_t, beneficial_t, upper_loss, lower_gain)


def executable_oracle(
    true_losses: Mapping[Subset, float],
    frozen: FrozenThresholds,
    true_guardrails: Mapping[Subset, Mapping[str, float]] | None = None,
) -> tuple[Subset | None, float]:
    feasible: list[Subset] = []
    for A, L_A in true_losses.items():
        tau_k = frozen.tau_by_k.get(len(A), frozen.gamma_t)
        ok = (L_A <= frozen.gamma_t) and ((L_A - tau_k) <= 0.0)
        if ok and frozen.guardrail_ceilings:
            g_map = (true_guardrails or {}).get(A, {})
            for g_name, g_ceil in frozen.guardrail_ceilings.items():
                if g_name in g_map and float(g_map[g_name]) > g_ceil:
                    ok = False
                    break
        if ok:
            feasible.append(A)

    if not feasible:
        return None, float("nan")

    min_L = min(float(true_losses[A]) for A in feasible)
    near_best = [A for A in feasible if float(true_losses[A]) <= min_L + frozen.eps_L]
    best_A = min(near_best, key=_canonical_key)
    return best_A, float(true_losses[best_A])
