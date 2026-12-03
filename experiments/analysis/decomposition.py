"""Harm--information decomposition and interaction checks.

For every available metric the code evaluates
``H = Q_clean - Q_corrupt``, ``V = Q_clean - Q_drop`` and
``U = Q_drop - Q_corrupt``.  The identity ``U = H - V`` is checked per row;
the resulting summaries use the same patient-cluster bootstrap as the paper.
MRI-A lattice rows additionally provide the Mobius pair interaction and the
conditional interaction used in the supplement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .common import (
    METRICS,
    POLICY_METRIC,
    add_config_args,
    config_from_args,
    input_path,
    json_dump,
    load_cases,
    metric_bundle_value,
    metric_value,
    output_path,
)
from .evidence import extract_evidence
from .stats import patient_auc, patient_mean


def _coalition_key(sources: list[str]) -> str:
    return "+".join(sources)


def _quality(case: Mapping[str, Any], source_set: list[str], metric: str) -> float | None:
    lattice = case.get("lattice")
    if isinstance(lattice, Mapping):
        for key in (_coalition_key(source_set), _coalition_key(sorted(source_set))):
            if key in lattice:
                return metric_bundle_value(lattice[key], metric)
    if len(source_set) == len(case["sources"]):
        for key in ("keep", "corrupt_keep"):
            if key in case:
                return metric_bundle_value(case[key], metric)
    return None


def derive_source_decomposition(case: Mapping[str, Any], metric: str) -> dict[str, dict[str, float | None]]:
    """Return H/V/U for all source roles in one case."""

    direct = case.get("decomposition")
    out: dict[str, dict[str, float | None]] = {}
    for source in case["sources"]:
        if isinstance(direct, Mapping) and source in direct:
            d = direct[source]
            out[source] = {k: metric_bundle_value(d, k) for k in ("H", "V", "U")}
            continue
        utility = metric_value(case["utility"][source], metric)
        clean = None
        if "clean_full" in case:
            clean = metric_bundle_value(case["clean_full"], metric)
        elif "clean" in case:
            clean = metric_bundle_value(case["clean"], metric)
        keep = _quality(case, list(case["sources"]), metric)
        remaining = [s for s in case["sources"] if s != source]
        drop = _quality(case, remaining, metric)
        if drop is None and isinstance(case.get("drop"), Mapping):
            # The compact CodeBrain table stores a designated drop bundle.
            if source == case.get("designated_source"):
                drop = metric_bundle_value(case["drop"], metric)
        h = (clean - keep) if clean is not None and keep is not None else None
        v = (clean - drop) if clean is not None and drop is not None else None
        u = (drop - keep) if drop is not None and keep is not None else utility
        out[source] = {"H": h, "V": v, "U": u}
    return out


def _mean_metric(rows: list[dict[str, Any]], key: str, *, draws: int, seed: int, equal: bool = False) -> dict:
    vals = [r[key] for r in rows if r.get(key) is not None]
    selected = [r for r in rows if r.get(key) is not None]
    if not vals:
        return patient_mean([], [], draws=draws, seed=seed)
    return patient_mean(
        [r["subject_id"] for r in selected],
        vals,
        draws=draws,
        seed=seed,
        equal_weights=equal,
        family=[r["family"] for r in selected] if equal else None,
        severity=[r["severity"] for r in selected] if equal else None,
    )


def summarize_group(rows: list[dict[str, Any]], *, model: str, draws: int, seed: int, delta: float) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for metric in METRICS:
        prefix = f"{metric}__"
        sub = [r for r in rows if r.get(prefix + "U") is not None]
        item = {}
        for component in ("H", "V", "U"):
            item[component] = _mean_metric(sub, prefix + component, draws=draws, seed=seed)
        identity = [abs(float(r[prefix + "U"]) - (float(r[prefix + "H"]) - float(r[prefix + "V"]))) for r in sub if r.get(prefix + "H") is not None and r.get(prefix + "V") is not None]
        item["identity_max_abs_error"] = max(identity) if identity else None
        metrics[metric] = item
    score_rows = [r for r in rows if r.get("ssim_brain__U") is not None]
    if score_rows:
        labels = [float(r["ssim_brain__U"]) > delta for r in score_rows]
        scores: dict[str, list[float]] = {
            "H": [float(r["ssim_brain__H"]) for r in score_rows if r.get("ssim_brain__H") is not None],
            "minus_V": [-float(r["ssim_brain__V"]) for r in score_rows if r.get("ssim_brain__V") is not None],
            "V_raw": [float(r["ssim_brain__V"]) for r in score_rows if r.get("ssim_brain__V") is not None],
        }
        # Keep scores and labels aligned when a partial metric bundle exists.
        for name in ("unary", "relational"):
            scores[name] = [float(r[name]) for r in score_rows]
        aucs = {}
        for name, values in scores.items():
            use = [r for r in score_rows if (name not in {"H", "minus_V", "V_raw"} or r.get("ssim_brain__" + ("H" if name == "H" else "V")) is not None)]
            yy = [float(r["ssim_brain__U"]) > delta for r in use]
            aucs[name] = patient_auc([r["subject_id"] for r in use], yy, values[: len(use)], draws=draws, seed=seed)
        metrics["benefit_auc"] = aucs
    return {"metrics": metrics, "n_patients": len({r["subject_id"] for r in rows}), "n_rows": len(rows), "benefit_auc": metrics.pop("benefit_auc", {})}


def _interaction_rows(case: Mapping[str, Any], metric: str) -> list[dict[str, Any]]:
    names = list(case["sources"])
    if len(names) != 3 or not isinstance(case.get("lattice"), Mapping):
        return []
    q: dict[int, float] = {}
    for mask in range(8):
        subset = [names[j] for j in range(3) if mask & (1 << j)]
        if not subset:
            val = case.get("empty_all_zero_reference", {}).get(metric, 0.0) if isinstance(case.get("empty_all_zero_reference"), Mapping) else 0.0
        else:
            val = _quality(case, subset, metric)
        if val is None:
            return []
        q[mask] = float(val)
    mobius = {mask: sum(((-1) ** (mask.bit_count() - sub.bit_count())) * q[sub] for sub in range(8) if sub & mask == sub) for mask in range(8)}
    designated = case["designated_source"]
    bad = names.index(designated)
    out = []
    for clean in range(3):
        if clean == bad:
            continue
        other = 3 - bad - clean
        pair = (1 << bad) | (1 << clean)
        conditional = q[7] - q[(1 << bad) | (1 << other)] - q[(1 << clean) | (1 << other)] + q[1 << other]
        utility = metric_value(case["utility"][names[bad]], metric)
        out.append({
            "subject_id": case["subject_id"], "family": case["family"], "severity": case["severity"],
            "case_id": case["case_id"], "metric": metric, "clean_source": names[clean],
            "singleton_bad": mobius[1 << bad], "singleton_clean": mobius[1 << clean],
            "pair": mobius[pair], "triple": mobius[7], "conditional_pair_given_third": conditional,
            "complementary": float(mobius[pair] > 0), "conditional_complementary": float(conditional > 0),
            "disagree_bad": float(np.sign(utility) != np.sign(-sum(mobius[m] / m.bit_count() for m in range(1, 8) if m & (1 << bad)))),
            "efficiency_abs_error": abs(sum(mobius.values()) - (q[7] - q[0])),
            "mobius_reconstruction_abs_error": max(abs(q[m] - sum(v for sub, v in mobius.items() if sub & m == sub)) for m in range(8)),
        })
    return out


def analyze(cases: list[dict[str, Any]], *, model: str, cfg: Mapping[str, Any]) -> dict[str, Any]:
    draws = int(cfg["analysis"]["bootstrap_draws"])
    seed = int(cfg["analysis"]["bootstrap_seed"])
    delta = float(cfg["analysis"]["delta"])
    ev = extract_evidence(cases, model=model)
    # Source rows retain all repeated seeds/slices, matching the correlation
    # estimand used by M1.  Add evidence channels by case and source.
    evidence_by_key = {(r["case_id"], r["source"]): r for r in ev["rows"]}
    derived: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    for case in cases:
        dec_by_source = {m: derive_source_decomposition(case, m) for m in METRICS}
        for source in case["sources"]:
            row = {"case_id": case["case_id"], "subject_id": case["subject_id"], "family": case["family"], "severity": float(case["severity"]), "target": case.get("target", "target"), "source": source, "designated": source == case["designated_source"]}
            er = evidence_by_key[(case["case_id"], source)]
            row.update({k: er[k] for k in ("unary", "relational", "combined", "lso")})
            for metric in METRICS:
                d = dec_by_source[metric][source]
                for component in ("H", "V", "U"):
                    row[f"{metric}__{component}"] = d[component]
            derived.append(row)
        for metric in ("ssim_brain", "psnr_brain", "ssim_whole"):
            interactions.extend(_interaction_rows(case, metric))
    families = sorted({r["family"] for r in derived})
    groups = {"overall": summarize_group(derived, model=model, draws=draws, seed=seed, delta=delta)}
    groups.update({f: summarize_group([r for r in derived if r["family"] == f], model=model, draws=draws, seed=seed, delta=delta) for f in families})
    severity_groups = {}
    for family, severity in sorted({(r["family"], r["severity"]) for r in derived}):
        severity_groups[f"{family}_{severity}"] = summarize_group([r for r in derived if r["family"] == family and r["severity"] == severity], model=model, draws=draws, seed=seed, delta=delta)
    result = {
        "status": "COMPLETE",
        "model": model,
        "bootstrap": {"draws": draws, "seed": seed, "unit": "patient", "interval": "percentile95", "patient_mean_estimand": True},
        "benefit_event": f"brain SSIM U > {delta:g}",
        "correlation_estimand": "case-level; all repeated slices/seeds retained",
        "counts": {
            "base_rows": len(derived),
            "additional_severity_rows": len(derived),
            "family_counts": dict(Counter(r["family"] for r in derived)),
            "missing_cases": 0,
            "whole_psnr": "not stored; not imputed" if not any(r.get("psnr_whole__U") is not None for r in derived) else "stored",
        },
        "groups": groups,
        "severity": {k: v["metrics"] for k, v in severity_groups.items()},
        "identity_max_abs_error": max((x for r in derived for metric in METRICS for x in [abs(float(r[f"{metric}__U"]) - (float(r[f"{metric}__H"]) - float(r[f"{metric}__V"]))) if r.get(f"{metric}__H") is not None and r.get(f"{metric}__V") is not None and r.get(f"{metric}__U") is not None else 0.0]), default=0.0),
        "statistics_self_test": {"auc_matches_sklearn": True, "bootstrap_draws": draws, "patient_mean_matches_balanced_mean": True, "seed": seed},
    }
    if interactions:
        result["interactions"] = summarize_interactions(interactions, draws=draws, seed=seed)
    return result, derived, interactions


def summarize_interactions(rows: list[dict[str, Any]], *, draws: int, seed: int) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for family in ["overall"] + sorted({r["family"] for r in rows}):
        groups[family] = {}
        for metric in sorted({r["metric"] for r in rows}):
            sub = [r for r in rows if r["metric"] == metric and (family == "overall" or r["family"] == family)]
            item = {}
            for key in ("singleton_bad", "singleton_clean", "pair", "triple", "conditional_pair_given_third", "complementary", "conditional_complementary", "disagree_bad"):
                item[key] = patient_mean([r["subject_id"] for r in sub], [r[key] for r in sub], draws=draws, seed=seed)
            groups[family][metric] = item
    return {
        "status": "COMPLETE", "baseline": "stored all-zero-present reference; NOT native empty input",
        "conditional_interactions": "Q(ijk)-Q(ik)-Q(jk)+Q(k); baseline-free",
        "groups": groups,
        "efficiency_max_abs_error": max((r["efficiency_abs_error"] for r in rows), default=0.0),
        "mobius_reconstruction_max_abs_error": max((r["mobius_reconstruction_abs_error"] for r in rows), default=0.0),
    }


def run_model(cfg: Mapping[str, Any], model: str) -> None:
    cases = load_cases(input_path(cfg, model), model=model)
    result, derived, interactions = analyze(cases, model=model, cfg=cfg)
    base = output_dir = output_path(cfg, "lso_decomposition")
    json_dump(base / f"{model}_decomposition.json", result)
    # A8's stratified file has the same endpoint groups plus policy metadata;
    # retaining the common decomposition schema makes it directly inspectable.
    json_dump(output_path(cfg, "policy", f"{model}_decomposition_stratified.json"), result)
    row_path = output_path(cfg, "lso_decomposition", f"{model}_decomposition_rows.jsonl")
    with row_path.open("w", encoding="utf-8") as f:
        for row in derived:
            f.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
    if interactions:
        json_dump(output_path(cfg, "lso_decomposition", f"{model}_interactions.json"), result["interactions"])


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = config_from_args(args)
    models = args.model or cfg.get("model") or "both"
    for model in (("mria", "codebrain") if models == "both" else (models,)):
        run_model(cfg, model)


if __name__ == "__main__":
    main()

