"""Paired augmentation check matching results/review_checks/e1_paired.json."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from . import cluster_stats as st
from .common import now, read, rows, save
from .config import output_path, parse_config
from .decompose import METRICS


def load(path):
    records = list(rows(path))
    result = {(r["case_id"], r["source_slot"]): r for r in records}
    if len(result) != len(records):
        raise ValueError("Duplicate case/source rows: " + str(path))
    return result


def clean_references(records):
    result = {}
    for row in records.values():
        if row["family"] == "natural":
            key = (row["slice_index"], row["axial_index"], row["target"])
            if key in result and result[key] != row["keep"]:
                raise ValueError("Inconsistent clean baseline")
            result[key] = row["keep"]
    return result


def summarize(items, labels):
    patients = [v["patient"] for v in items]
    array = np.array([v["values"] for v in items])
    out = {"n_patients": len(patients), "n_rows": sum(v["n_rows"] for v in items), "metrics": {}}
    for mi, metric in enumerate(METRICS):
        out["metrics"][metric] = {}
        for vi, label in enumerate(labels):
            values = array[:, :, mi, vi]
            out["metrics"][metric][label] = {
                "original": st.mean(patients, values[:, 0]),
                "augmented": st.mean(patients, values[:, 1]),
                "aug_minus_original": st.mean(patients, values[:, 1] - values[:, 0]),
            }
            for value in out["metrics"][metric][label].values():
                value["n_rows"] = out["n_rows"]
    return out


def run(cfg):
    st.configure(cfg)
    original = Path(cfg["paths"]["baseline_evaluation"])
    augmented = output_path(cfg, "evaluation")
    names = sorted(p.name for p in original.glob("IXI*.jsonl"))
    if not names or set(names) != {p.name for p in augmented.glob("IXI*.jsonl")}:
        raise ValueError("Both evaluations must contain exactly the same subjects")
    groups, natural = defaultdict(list), []
    nraw = nsyn = 0
    maximum = 0.0
    fields = (
        "subject",
        "slice_index",
        "axial_index",
        "target",
        "source",
        "family",
        "severity",
        "injected",
        "designated",
        "donor_subject",
        "donor_slice",
    )
    for name in names:
        old, new = load(original / name), load(augmented / name)
        if old.keys() != new.keys():
            raise ValueError("Case/source pairing differs: " + name)
        clean = [clean_references(value) for value in (old, new)]
        if clean[0].keys() != clean[1].keys():
            raise ValueError("Clean-reference pairing differs: " + name)
        nraw += len(old)
        bygroup, nat = defaultdict(list), []
        for key, a in old.items():
            b = new[key]
            if any(a.get(field) != b.get(field) for field in fields):
                raise ValueError("Case metadata differs: " + name)
            ck = (a["slice_index"], a["axial_index"], a["target"])
            if a["family"] == "natural":
                values = np.array(
                    [[r["keep"][m], r["remove"][m] - r["keep"][m]] for r in (a, b) for m in METRICS]
                ).reshape(2, 4, 2)
                nat.append(values)
                continue
            if not a["injected"]:
                continue
            values = []
            for model, row in enumerate((a, b)):
                q = clean[model][ck]
                v = np.array(
                    [
                        [
                            q[m] - row["keep"][m],
                            q[m] - row["remove"][m],
                            row["remove"][m] - row["keep"][m],
                        ]
                        for m in METRICS
                    ]
                )
                maximum = max(maximum, float(np.abs(v[:, 0] - v[:, 1] - v[:, 2]).max()))
                values.append(v)
            values = np.array(values)
            nsyn += 1
            for group in ("overall", a["family"], a["family"] + "_severity_" + str(a["severity"])):
                bygroup[group].append(values)
        subject = Path(name).stem
        for group, values in bygroup.items():
            groups[group].append(
                {"patient": subject, "n_rows": len(values), "values": np.mean(values, axis=0)}
            )
        natural.append({"patient": subject, "n_rows": len(nat), "values": np.mean(nat, axis=0)})
    training = read(output_path(cfg, "train") / "training.json")
    result = {
        "status": "COMPLETE",
        "completed_utc": now(),
        "registration_sha256": "",
        "bootstrap": {
            "draws": st.BOOT,
            "seed": st.SEED,
            "unit": "patient",
            "interval": "percentile95",
        },
        "n_patients": len(names),
        "synthetic_designated_rows": nsyn,
        "raw_source_rows": nraw,
        "identity_max_abs_error": maximum,
        "pairing": "Exact case_id/source_slot, axial index, slice, target, source, family, severity, donor; all original rows present",
        "sources_sha256": {},
        "training": training,
        "groups": {group: summarize(values, ["H", "V", "U"]) for group, values in groups.items()},
        "natural_and_synthetic_clean_baseline": summarize(
            natural, ["keep_all", "natural_removal_U"]
        ),
        "clean_note": "Natural/unmodified keep-all is the clean counterfactual for synthetic harm; no independent pristine acquisition exists.",
        "training_replication_limit": "One training seed; patient CIs condition on these fitted models and do not estimate training-seed variability.",
    }
    if maximum >= 1e-10:
        raise ValueError("Harm-information identity failed")
    save(output_path(cfg, "analysis") / "e1_paired.json", result)
    return result


def main(argv=None):
    cfg, _ = parse_config(__doc__, argv)
    run(cfg)


if __name__ == "__main__":
    main()
