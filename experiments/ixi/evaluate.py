"""Natural addition/deletion and synthetic interventions for results/ixi/*.json.

The two singleton reconstructions and keep-all exhaust the nonempty K=2
lattice. Relational evidence is symmetric, so source attribution ties at 0.5.
LSO requires K>=3 and is undefined for this two-source testbed.
"""

from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import time
import numpy as np
import torch
from .common import (
    MODS,
    load_subject,
    sample_indices,
    unary_features,
    ssim_map,
    stable_seed,
    corrupt,
    metrics,
    utility,
    artifact_metrics,
    append,
    save,
    subject_groups,
)
from .config import output_path, parse_config
from .model import load_model, predict


def calibration(cfg, model, train_rows):
    features = defaultdict(list)
    distances = defaultdict(list)
    for row in train_rows:
        images, _, _ = load_subject(cfg, row["subject"])
        idx = sample_indices(len(images), cfg["evaluation"]["calibration_slices"])
        arr = np.array(images[idx], dtype=np.float32)
        for role in range(3):
            features[role].append(np.stack([unary_features(a) for a in arr[:, role]]))
        for target in range(3):
            source = [i for i in range(3) if i != target]
            a = predict(model, arr[:, [source[0]]], target)
            b = predict(model, arr[:, [source[1]]], target)
            distances[target].extend([float(1 - ssim_map(x, y).mean()) for x, y in zip(a, b)])
    unary = {}
    rel = {}
    for role, patients in features.items():
        mean = np.mean([p.mean(0) for p in patients], axis=0)
        second = np.mean([(p * p).mean(0) for p in patients], axis=0)
        std = np.sqrt(np.maximum(second - mean * mean, 0))
        unary[str(role)] = {"mean": mean.tolist(), "std": np.maximum(std, 1e-8).tolist()}
    for target, v in distances.items():
        med = float(np.median(v))
        mad = float(np.median(np.abs(np.array(v) - med)))
        rel[str(target)] = {"median": med, "scale": max(1.4826 * mad, 1e-8)}
    return {
        "unary": unary,
        "relational": rel,
        "train_patients": [r["subject"] for r in train_rows],
        "pilot": False,
    }


def u_score(image, role, cal):
    c = cal["unary"][str(role)]
    return float(np.linalg.norm((unary_features(image) - np.array(c["mean"])) / np.array(c["std"])))


def make_cases(cfg, row, train_rows):
    images, masks, meta = load_subject(cfg, row["subject"])
    indices = sample_indices(len(images), cfg["evaluation"]["slices"])
    eligible = sorted(
        [r for r in train_rows if r["site"] == row["site"]], key=lambda r: r["subject"]
    )
    if not eligible:
        raise ValueError("no same-site train donor")
    donor_row = eligible[stable_seed(cfg["seed"], "donor", row["subject"]) % len(eligible)]
    donor_images, _, _ = load_subject(cfg, donor_row["subject"])
    for target in cfg["evaluation"]["targets"]:
        source = [i for i in range(3) if i != target]
        cases = []
        for j in indices:
            arr = np.array(images[j], dtype=np.float32)
            mask = np.array(masks[j], dtype=bool)
            donor_index = round(j / max(len(images) - 1, 1) * (len(donor_images) - 1))
            base = {
                "subject": row["subject"],
                "site": row["site"],
                "target": MODS[target],
                "slice_index": j,
                "axial_index": meta["axial_indices"][j],
                "source_roles": [MODS[i] for i in source],
            }
            cases.append(
                (
                    {**base, "family": "natural", "severity": 0.0, "designated": -1},
                    arr[source],
                    arr[target],
                    mask,
                )
            )
            for designated in range(2):
                for family in cfg["evaluation"]["families"]:
                    for severity in cfg["evaluation"]["severities"]:
                        pair = arr[source].copy()
                        pair[designated] = corrupt(
                            pair[designated],
                            family,
                            severity,
                            stable_seed(cfg["seed"], row["subject"], j, target, designated, family),
                            mask,
                            np.array(
                                donor_images[donor_index, source[designated]], dtype=np.float32
                            ),
                        )
                        cases.append(
                            (
                                {
                                    **base,
                                    "family": family,
                                    "severity": severity,
                                    "designated": designated,
                                    "donor_subject": (
                                        donor_row["subject"] if family == "swap" else None
                                    ),
                                    "donor_slice": donor_index if family == "swap" else None,
                                },
                                pair,
                                arr[target],
                                mask,
                            )
                        )
        yield target, source, cases


def evaluate_patient(cfg, model, row, train_rows, cal, output):
    rows_written = 0
    for target, source, cases in make_cases(cfg, row, train_rows):
        for start in range(0, len(cases), cfg["evaluation"]["block_size"]):
            block = cases[start : start + cfg["evaluation"]["block_size"]]
            pairs = np.array([x[1] for x in block])
            truth = np.array([x[2] for x in block])
            keep = predict(model, pairs, target)
            single = [predict(model, pairs[:, [j]], target) for j in range(2)]
            zeros = []
            replacements = []
            for removed in range(2):
                zero = pairs.copy()
                zero[:, removed] = 0
                zeros.append(predict(model, zero, target))
                estimated = predict(model, pairs[:, [1 - removed]], source[removed])
                replaced = pairs.copy()
                replaced[:, removed] = estimated
                replacements.append(predict(model, replaced, target))
            for i, (base, pair, gt, mask) in enumerate(block):
                km = metrics(keep[i], gt, mask)
                dist = float(1 - ssim_map(single[0][i], single[1][i]).mean())
                c = cal["relational"][str(target)]
                rel = (dist - c["median"]) / c["scale"]
                case_id = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
                for removed in range(2):
                    dm = metrics(single[1 - removed][i], gt, mask)
                    zm = metrics(zeros[removed][i], gt, mask)
                    cm = metrics(replacements[removed][i], gt, mask)
                    out = {
                        **base,
                        "case_id": case_id,
                        "source": MODS[source[removed]],
                        "source_slot": removed,
                        "injected": int(removed == base["designated"]),
                        "unary": u_score(pair[removed], source[removed], cal),
                        "relational": rel,
                        "relational_distance": dist,
                        **artifact_metrics(pair[removed]),
                        "keep": km,
                        "remove": dm,
                        "zero": zm,
                        "replace": cm,
                        "utility_remove": utility(dm, km),
                        "utility_zero": utility(zm, km),
                        "utility_replace": utility(cm, km),
                    }
                    if base["family"] == "natural":
                        out["clean_addition"] = {k: -v for k, v in out["utility_remove"].items()}
                    append(output, out)
                    rows_written += 1
    return rows_written


def run(cfg):
    torch.set_num_threads(cfg["runtime"]["threads"])
    groups = subject_groups(cfg)
    train_rows = groups["train"]
    test_rows = groups[cfg["evaluation"]["split"]]
    if set(r["subject"] for r in train_rows) & set(r["subject"] for r in test_rows):
        raise ValueError("Evaluation subjects overlap calibration subjects")
    model, checkpoint = load_model(cfg)
    out = output_path(cfg, "evaluation")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("IXI*.jsonl")):
        raise ValueError("Evaluation already exists; select a separate --out")
    start = time.time()
    cal = calibration(cfg, model, train_rows)
    save(out / "calibration.json", cal)
    total = 0
    for row in test_rows:
        output = out / (row["subject"] + ".jsonl")
        temporary = output.with_suffix(".jsonl.partial")
        if temporary.exists():
            raise ValueError("An incomplete output exists: " + str(temporary))
        total += evaluate_patient(cfg, model, row, train_rows, cal, temporary)
        temporary.replace(output)
        print("Evaluated", row["subject"], total, flush=True)
    report = {
        "step": checkpoint["step"],
        "rows": total,
        "subjects": [r["subject"] for r in test_rows],
        "elapsed_seconds": time.time() - start,
        "config": cfg,
    }
    save(out / "evaluation.json", report)
    return report


def main(argv=None):
    cfg, _ = parse_config(__doc__, argv)
    run(cfg)


if __name__ == "__main__":
    main()
