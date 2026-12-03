"""Summarize paired outcomes with the schemas of
``results/codebrain/endpoints.json`` and
``results/review_checks/e4_codebrain_position0.json``.

Only these descriptive summaries live here. Detection, fitted policies,
decomposition AUROCs, and mixture statistics belong to experiments/analysis.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import artifact, evaluation_cases, load_config, read_rows, sha256, write_json
from .intervene import cells


@lru_cache(maxsize=8)
def bootstrap_weights(count, draws, seed):
    indices = np.random.default_rng(seed).integers(0, count, size=(draws, count))
    weights = np.zeros((draws, count))
    np.add.at(weights, (np.repeat(np.arange(draws), count), indices.ravel()), 1)
    return weights


def patient_mean(ids, values, draws=10000, seed=2027):
    """Exact unstratified patient bootstrap used by the position-0 summary."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("summary requires nonempty, finite outcomes")
    patients = sorted(set(ids))
    lookup = {patient: index for index, patient in enumerate(patients)}
    indices = np.asarray([lookup[patient] for patient in ids])
    sums = np.bincount(indices, weights=values)
    patient_values = sums / np.bincount(indices)
    distribution = bootstrap_weights(len(patients), draws, seed) @ patient_values / len(patients)
    return dict(mean=float(patient_values.mean()), ci95=np.quantile(distribution, [0.025, 0.975]).tolist(),
                n_patients=len(patients), n_rows=len(values))


def paired_summary(rows, name, draws, seed):
    by_patient = defaultdict(list)
    for row in rows:
        by_patient[row["subject_id"]].append((row["keep"][name], row["drop"][name]))
    ordered = [np.asarray(by_patient[p], dtype=np.float64) for p in sorted(by_patient)]
    keep = np.asarray([v[:, 0].mean() for v in ordered])
    drop = np.asarray([v[:, 1].mean() for v in ordered])
    delta = np.asarray([(v[:, 1] - v[:, 0]).mean() for v in ordered])
    if not np.isfinite(np.r_[keep, drop, delta]).all():
        raise ValueError("paired metrics must be finite")
    # Draw patients in the same order using the same RNG as the original sweep.
    indices = np.random.default_rng(seed).integers(0, len(delta), size=(draws, len(delta)))
    distribution = delta[indices].mean(axis=1)
    return dict(metric=name, mean=float(delta.mean()),
                patient_bootstrap_95_ci=np.quantile(distribution, [0.025, 0.975]).tolist(),
                n_patients=len(delta), n_cases=len(rows), keep_patient_mean=float(keep.mean()),
                drop_patient_mean=float(drop.mean()), delta_definition="known_corruption_drop_minus_corrupted_keep")


def summarize(config):
    draws, seed = int(config["bootstrap"]["draws"]), int(config["bootstrap"]["seed"])
    references = {row["case_id"]: row for row in evaluation_cases(config)}
    expected = {(case, family, position, severity) for case in references
                for family, severity in cells(config) for position in config["positions"]}
    by_cell, seen = defaultdict(list), set()
    for row in read_rows(artifact(config, "interventions")):
        key = (row["case_id"], row["family"], row["position"], row["severity"])
        if key in seen or key not in expected:
            raise ValueError(f"duplicate or unexpected intervention cell {key}")
        if row["subject_id"] != references[row["case_id"]]["subject_id"]:
            raise ValueError("case ID and subject do not match the manifest")
        seen.add(key)
        by_cell[key[1:]].append({k: row[k] for k in ("subject_id", "keep", "drop")})
    if seen != expected:
        raise ValueError(f"incomplete intervention grid: missing {len(expected - seen)} rows")
    summaries = {}
    for (family, position, severity), rows in sorted(by_cell.items()):
        summaries[f"{family}_position{position}_severity{severity}"] = dict(
            family=family, corruption_position=position, corruption_severity=severity,
            metrics={name: paired_summary(rows, name, draws, seed)
                     for name in ("ssim", "psnr", "masked_ssim", "masked_psnr")})
    result = dict(schema="n3-codebrain-sweep-v1", n_patients=len({r["subject_id"] for r in references.values()}),
                  n_cells=len(summaries), cases_per_cell=len(references),
                  bootstrap=dict(draws=draws, seed=seed, unit="patient", interval="percentile 95%"),
                  cells=summaries, raw_sha256=sha256(artifact(config, "interventions")),
                  analysis_source_sha256=sha256(__file__), table1_cell_rule="severity=1, position=0", target_access=False)
    write_json(artifact(config, "endpoints"), result)
    if 0 in config["positions"]:
        summarize_position0(config, draws, seed, expected)
    print(f"Summarized {len(seen)} paired outcomes in {len(summaries)} cells.")
    return result


def summarize_position0(config, draws, seed, expected):
    path = artifact(config, "decomposition")
    rows = [row for row in read_rows(path) if row["position"] == 0]
    keys = [(r["case_id"], r["family"], 0, r["severity"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {k for k in expected if k[2] == 0}:
        raise ValueError("position-0 decomposition grid is incomplete or duplicated")
    result = dict(status="COMPLETE",
                  population="position 0, all stored K values and all stored severity cells; exact Figure 4 position filter",
                  source=Path(config["files"]["decomposition"]).as_posix(), source_sha256=sha256(path),
                  n_patients=len({r["subject_id"] for r in rows}), n_rows=len(rows),
                  K_values=sorted({r["k_inputs"] for r in rows}),
                  bootstrap=dict(draws=draws, seed=seed, unit="patient"), groups={})
    for family in ["overall"] + sorted({row["family"] for row in rows}):
        selected = rows if family == "overall" else [row for row in rows if row["family"] == family]
        ids = [row["subject_id"] for row in selected]
        result["groups"][family] = dict(
            n_patients=len(set(ids)), n_rows=len(selected), severity_values=sorted({row["severity"] for row in selected}),
            metrics={name: {quantity: patient_mean(ids, [row["metrics"][name][quantity] for row in selected], draws, seed)
                            for quantity in ("H", "V", "U")} for name in ("ssim_brain", "psnr_brain")})
    write_json(artifact(config, "position0_summary"), result)
    return result


def main(argv=None):
    summarize(load_config(argv, __doc__))


if __name__ == "__main__":
    main()
