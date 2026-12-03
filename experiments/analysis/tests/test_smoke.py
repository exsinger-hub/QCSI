"""End-to-end CPU smoke test for the analysis package."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from experiments.analysis import baselines, calibration, cross_testbed, decomposition, diagnostics, evidence, lso, policies


def _bundle(value: float) -> dict[str, float]:
    return {"ssim_brain": value, "psnr_brain": value * 10.0, "ssim_whole": value, "psnr_whole": value * 10.0}


def _case(patient: int, index: int, family: str) -> dict:
    names = ["s0", "s1", "s2"]
    keep = 0.70 + 0.002 * patient
    utility = {s: _bundle(0.01 * (j - 1) + 0.003 * ((patient + j) % 2)) for j, s in enumerate(names)}
    # D_ij is deliberately a small perturbation of U_i so the median score is
    # meaningful while still exercising the pseudo-target path.
    pseudo = {s: {t: _bundle(utility[s]["ssim_brain"] + 0.001 * (j + 1)) for j, t in enumerate(names) if t != s} for s in names}
    lso_score = {s: _bundle(float(np.median([v["ssim_brain"] for v in pseudo[s].values()]))) for s in names}
    clean = 0.95
    lattice = {}
    for mask in range(1, 8):
        subset = [names[j] for j in range(3) if mask & (1 << j)]
        value = keep if len(subset) == 3 else keep + 0.01 * (3 - len(subset))
        lattice["+".join(subset)] = _bundle(value)
    # Ensure the deletion endpoint obeys the same utility used above.
    for j, source in enumerate(names):
        remaining = [s for s in names if s != source]
        lattice["+".join(remaining)] = _bundle(keep + utility[source]["ssim_brain"])
    evidence_map = {s: {"unary": float((patient + j) % 5) / 5.0, "relational": float(j) / 3.0} for j, s in enumerate(names)}
    return {
        "schema": "lso-case-v1", "case_id": f"case-{patient}-{index}", "subject_id": f"P-{patient:02d}", "family": family,
        "severity": 1.0, "target": "t", "sources": names, "designated_source": names[patient % 3],
        "utility": utility, "lso": lso_score, "pseudo_effects": pseudo, "evidence": evidence_map,
        "clean_full": _bundle(clean), "lattice": lattice, "empty_all_zero_reference": _bundle(0.0),
        "residuals": {s: {"self": 0.2 + 0.01 * j, "other": 0.1 + 0.01 * (2 - j)} for j, s in enumerate(names)},
    }


def test_smoke(tmp_path: Path) -> None:
    data = tmp_path / "data"
    out = tmp_path / "out"
    data.mkdir()
    rows = [_case(i, j, "bias" if j == 0 else "motion") for i in range(10) for j in range(2)]
    for model in ("mria", "codebrain"):
        with (data / f"{model}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    config = {
        "data_root": str(tmp_path), "out": str(out), "inputs": {"mria": "data/mria.jsonl", "codebrain": "data/codebrain.jsonl"},
        "analysis": {"delta": 0.002, "bootstrap_draws": 101, "bootstrap_seed": 2027, "folds": 5, "prevalences": [0.0, 0.25, 1.0], "device": "cpu"},
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    for model in ("mria", "codebrain"):
        evidence.run_model if False else None
        cases = __import__("experiments.analysis.common", fromlist=["load_cases"]).load_cases(data / f"{model}.jsonl", model=model)
        ev = evidence.extract_evidence(cases, model=model)
        assert len(ev["rows"]) == len(rows) * 3
        decomposition.run_model(__import__("experiments.analysis.common", fromlist=["load_config"]).load_config(cfg_path), model)
        lso.run_model(__import__("experiments.analysis.common", fromlist=["load_config"]).load_config(cfg_path), model)
        policies.run_model(__import__("experiments.analysis.common", fromlist=["load_config"]).load_config(cfg_path), model)
        baselines.run_model(__import__("experiments.analysis.common", fromlist=["load_config"]).load_config(cfg_path), model)
        calibration.run_model(__import__("experiments.analysis.common", fromlist=["load_config"]).load_config(cfg_path), model)
        diagnostics.run_model(__import__("experiments.analysis.common", fromlist=["load_config"]).load_config(cfg_path), model)
    cross_testbed.run(__import__("experiments.analysis.common", fromlist=["load_config"]).load_config(cfg_path))
    assert (out / "policy" / "mria_nested_policies.json").exists()
    assert (out / "lso_decomposition" / "codebrain_lso_evaluation.json").exists()
    assert (out / "cross_testbed" / "cross_testbed.json").exists()
    result = json.loads((out / "policy" / "mria_nested_policies.json").read_text(encoding="utf-8"))
    assert set(result["groups"]["overall"]["policies"]) >= {"LSO", "unary", "relational", "combined", "keep_all", "label_informed", "single_deletion_oracle"}

