from __future__ import annotations

from typing import Hashable, Mapping, Sequence

import numpy as np

from .metrics import ssim_loss
from .stats import BOOTSTRAP_SEED, patient_mean


def compute_bade(img_after_add_policy: np.ndarray, img_clean_baseline: np.ndarray) -> float:
    return float(ssim_loss(np.asarray(img_after_add_policy, dtype=np.float64),
                           np.asarray(img_clean_baseline, dtype=np.float64)))


def compute_aurc(risks: Sequence[float], confidences: Sequence[float]) -> float:
    r = np.asarray(risks, dtype=np.float64)
    c = np.asarray(confidences, dtype=np.float64)
    if len(r) == 0:
        return float("nan")
    order = np.argsort(-c, kind="stable")
    r_sorted = r[order]
    cum_risk = np.cumsum(r_sorted) / np.arange(1, len(r_sorted) + 1)
    return float(np.mean(cum_risk))


def _patient_macro_summary(
    values: np.ndarray,
    patients: np.ndarray,
    mask: np.ndarray | None = None,
    n_draws: int = 2000,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, object]:
    if mask is not None:
        values = values[mask]
        patients = patients[mask]
    if len(values) == 0:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "n_patients": 0}
    res = patient_mean(patients.tolist(), values.tolist(), draws=n_draws, seed=seed)
    return {
        "mean": float(res["mean"]),
        "ci95": [float(res["ci95"][0]), float(res["ci95"][1])] if res["ci95"] else [float("nan"), float("nan")],
        "n_patients": int(res["n_units"]),
    }


def evaluate_four_contracts(
    patients: Sequence[Hashable],
    executed_losses: Sequence[float],
    oracle_losses: Sequence[float],
    keep_all_losses: Sequence[float],
    accepted_mask: Sequence[bool],
    is_harmful_case: Sequence[bool],
    dropped_harmful_correctly: Sequence[bool],
    is_clean_case: Sequence[bool],
    dropped_any_on_clean: Sequence[bool],
    bade_values: Sequence[float] | None = None,
    confidences: Sequence[float] | None = None,
    n_boot: int = 2000,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, object]:
    pats = np.asarray(patients)
    L_exec = np.asarray(executed_losses, dtype=np.float64)
    L_orac = np.asarray(oracle_losses, dtype=np.float64)
    L_keep = np.asarray(keep_all_losses, dtype=np.float64)
    acc = np.asarray(accepted_mask, dtype=bool)
    harm_case = np.asarray(is_harmful_case, dtype=bool)
    harm_hit = np.asarray(dropped_harmful_correctly, dtype=np.float64)
    clean_case = np.asarray(is_clean_case, dtype=bool)
    clean_fd = np.asarray(dropped_any_on_clean, dtype=np.float64)

    regret = np.where(acc, L_exec - L_orac, np.nan)
    keep_regret = L_keep - L_orac
    all_case_cost = np.where(acc, L_exec - L_orac, keep_regret)

    r_act = _patient_macro_summary(regret, pats, mask=acc & np.isfinite(regret), n_draws=n_boot, seed=seed)
    r_keep = _patient_macro_summary(keep_regret, pats, mask=np.isfinite(keep_regret), n_draws=n_boot, seed=seed)
    recov = (
        float((r_keep["mean"] - r_act["mean"]) / r_keep["mean"])
        if r_keep["mean"] and np.isfinite(r_keep["mean"]) and r_keep["mean"] > 0
        else float("nan")
    )

    out: dict[str, object] = {
        "R_act": r_act,
        "keep_all_R_act": r_keep,
        "oracle_margin_recovery": recov,
        "HarmRec": _patient_macro_summary(harm_hit, pats, mask=harm_case, n_draws=n_boot, seed=seed),
        "CleanFD": _patient_macro_summary(clean_fd, pats, mask=clean_case, n_draws=n_boot, seed=seed),
        "Coverage": _patient_macro_summary(acc.astype(np.float64), pats, n_draws=n_boot, seed=seed),
        "RetRisk": _patient_macro_summary(regret, pats, mask=acc & np.isfinite(regret), n_draws=n_boot, seed=seed),
        "all_case_decision_cost": _patient_macro_summary(all_case_cost, pats, mask=np.isfinite(all_case_cost), n_draws=n_boot, seed=seed),
    }
    if bade_values is not None:
        b = np.asarray(bade_values, dtype=np.float64)
        out["D_BADE"] = _patient_macro_summary(b, pats, mask=acc & np.isfinite(b), n_draws=n_boot, seed=seed)
    if confidences is not None:
        valid = np.isfinite(keep_regret) & np.isfinite(all_case_cost)
        out["AURC"] = compute_aurc(all_case_cost[valid], np.asarray(confidences, dtype=np.float64)[valid])
    return out
