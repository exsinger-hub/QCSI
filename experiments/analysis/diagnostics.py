"""Sign, rank, and pseudo-target diagnostics for LSO."""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any, Mapping

import numpy as np

from .common import add_config_args, config_from_args, input_path, json_dump, load_cases, metric_value, output_path
from .evidence import extract_evidence
from .stats import patient_mean, patient_spearman, sign_agreement


def _source_rows(cases: list[Mapping[str, Any]], evidence: Mapping[str, Any]) -> list[dict[str, Any]]:
    by = {(r["case_id"], r["source"]): r for r in evidence["rows"]}
    out = []
    for c in cases:
        for source in c["sources"]:
            out.append({"case_id": c["case_id"], "subject_id": c["subject_id"], "family": c["family"], "severity": c["severity"], "source": source, "designated": source == c["designated_source"], "utility": metric_value(c["utility"][source], "ssim_brain"), "lso": metric_value(c["lso"][source], "ssim_brain"), "evidence": by[(c["case_id"], source)]})
    return out


def _sign_summary(rows: list[dict[str, Any]], *, draws: int, seed: int) -> dict[str, Any]:
    if not rows:
        return {"n_rows": 0, "n_patients": 0, "agreement": None}
    ids = [r["subject_id"] for r in rows]
    return {
        "n_rows": len(rows), "n_patients": len(set(ids)), "rows": "sign(U)", "columns": "sign(score)", "sign_order": [-1, 0, 1],
        "agreement": sign_agreement(ids, [r["lso"] for r in rows], [r["utility"] for r in rows], draws=draws, seed=seed),
        "always_negative_agreement": sign_agreement(ids, [-1.0] * len(rows), [r["utility"] for r in rows], draws=draws, seed=seed),
        "spearman": patient_spearman(ids, [r["lso"] for r in rows], [r["utility"] for r in rows], draws=draws, seed=seed),
        "binary_positive_versus_nonpositive": {"positive_utility": int(sum(r["utility"] > 0 for r in rows)), "nonpositive_utility": int(sum(r["utility"] <= 0 for r in rows))},
    }


def analyze(cases: list[Mapping[str, Any]], *, model: str, draws: int, seed: int) -> dict[str, Any]:
    evidence = extract_evidence(cases, model=model)
    rows = _source_rows(cases, evidence)
    families = sorted({r["family"] for r in rows})
    designated = [r for r in rows if r["designated"]]
    clean = [r for r in rows if not r["designated"]]
    out = {
        "status": "COMPLETE", "model": model,
        "bootstrap": {"draws": draws, "seed": seed, "unit": "patient", "strata": "MEN/MET", "interval": "percentile 95%", "refit_during_bootstrap": False},
        "sign_definition": "Exact numpy.sign: negative, zero, positive; no utility margin. Policy benefit/harm margins are separate.",
        "aggregate_variants": {"all": _sign_summary(rows, draws=draws, seed=seed), "designated": _sign_summary(designated, draws=draws, seed=seed), "clean": _sign_summary(clean, draws=draws, seed=seed)},
        "families": {f: _sign_summary([r for r in rows if r["family"] == f], draws=draws, seed=seed) for f in families},
    }
    # Evidence rank correlations and sign agreement are useful diagnostics in
    # their own right and feed the cross-testbed table.
    out["evidence"] = {}
    for channel in ("unary", "relational", "combined"):
        out["evidence"][channel] = {
            "all": {"spearman": patient_spearman([r["subject_id"] for r in rows], [r["evidence"][channel] for r in rows], [r["utility"] for r in rows], draws=draws, seed=seed), "sign_agreement": sign_agreement([r["subject_id"] for r in rows], [r["evidence"][channel] for r in rows], [r["utility"] for r in rows], draws=draws, seed=seed)},
            "designated": {"spearman": patient_spearman([r["subject_id"] for r in designated], [r["evidence"][channel] for r in designated], [r["utility"] for r in designated], draws=draws, seed=seed), "sign_agreement": sign_agreement([r["subject_id"] for r in designated], [r["evidence"][channel] for r in designated], [r["utility"] for r in designated], draws=draws, seed=seed)},
        }
    pair_rows = []
    for c in cases:
        for source in c["sources"]:
            effects = c["pseudo_effects"].get(source, {})
            for pseudo, effect in effects.items():
                pair_rows.append({"subject_id": c["subject_id"], "family": c["family"], "source": source, "pseudo_target": pseudo, "D": metric_value(effect, "ssim_brain"), "U": metric_value(c["utility"][source], "ssim_brain"), "clean_pseudo": pseudo != c["designated_source"]})
    out["pair_effects"] = {
        "all": _sign_summary([{"subject_id": r["subject_id"], "family": r["family"], "lso": r["D"], "utility": r["U"]} for r in pair_rows], draws=draws, seed=seed),
        "clean_pseudo_only": _sign_summary([{"subject_id": r["subject_id"], "family": r["family"], "lso": r["D"], "utility": r["U"]} for r in pair_rows if r["clean_pseudo"]], draws=draws, seed=seed),
    }
    return out


def run_model(cfg: Mapping[str, Any], model: str) -> None:
    cases = load_cases(input_path(cfg, model), model=model)
    out = analyze(cases, model=model, draws=int(cfg["analysis"]["bootstrap_draws"]), seed=int(cfg["analysis"]["bootstrap_seed"]))
    json_dump(output_path(cfg, "policy", f"{model}_sign_diagnostics.json"), out)
    json_dump(output_path(cfg, "lso_decomposition", f"{model}_correlation_ci.json"), {"status": "COMPLETE", "model": model, "bootstrap": out["bootstrap"], "aggregate_variants": out["aggregate_variants"], "pair_effects": out["pair_effects"]})


def main() -> None:
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(); cfg = config_from_args(args)
    models = args.model or cfg.get("model") or "both"
    for model in (("mria", "codebrain") if models == "both" else (models,)):
        run_model(cfg, model)


if __name__ == "__main__":
    main()

