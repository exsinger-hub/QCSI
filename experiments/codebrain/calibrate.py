"""Fit clean-training evidence; scientific fields match
``results/cohort224/codebrain/calibration.json`` (execution metadata is omitted).
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from .adapter import CodeBrainAdapter
from .cases import SliceDataset, validate_cohorts
from .config import artifact, load_config, read_json, read_rows, write_json
from .metrics import ssim_map


def unary_features(image):
    image = np.asarray(image, dtype=np.float64)
    foreground = image > 0
    values = image[foreground]
    quantiles = np.quantile(values, [0.1, 0.5, 0.9]) if values.size else np.zeros(3, dtype=np.float64)
    gy, gx = np.gradient(image)
    # The published implementation averages gradient energy over the whole image.
    energy = float(np.mean(gy * gy + gx * gx))
    return np.asarray([energy, *quantiles.tolist(), float(foreground.mean())], dtype=np.float64)


def unary_score(features, reference):
    return float(np.linalg.norm((features - np.asarray(reference["mean"])) / np.asarray(reference["std"])))


def relative_scores(predictions):
    predictions = np.asarray(predictions, dtype=np.float32)
    count = len(predictions)
    if predictions.ndim != 3 or count < 2:
        raise ValueError("relational evidence requires at least two singleton predictions")
    distances = np.zeros((count, count), dtype=np.float64)
    for left in range(count):
        for right in range(left + 1, count):
            distances[left, right] = distances[right, left] = 1.0 - float(ssim_map(predictions[left], predictions[right]).mean())
    return np.asarray([np.median(np.delete(distances[i], i)) for i in range(count)], dtype=np.float64)


def evidence(sources, singleton_predictions, target, calibration):
    names = list(sources)
    raw = relative_scores(np.stack([singleton_predictions[s] for s in names]))
    reference = calibration["relational"][target + "|" + str(len(names))]
    calibrated = (raw - reference["median"]) / max(1.4826 * reference["mad"], 1e-6)
    return {name: dict(unary=unary_score(unary_features(sources[name]), calibration["unary"][name]),
                       relational=float(calibrated[i]), relational_raw=float(raw[i]))
            for i, name in enumerate(names)}


def calibrate(config, adapter=None):
    cohorts = read_json(config["cohort_file"])
    validate_cohorts(cohorts)
    rows = list(read_rows(artifact(config, "calibration_manifest")))
    if {r["subject_id"] for r in rows} != set(cohorts["train"]) or len(rows) != 8 * len(cohorts["train"]):
        raise ValueError("calibration must cover exactly the eight-case panel of every training patient")
    adapter = adapter or CodeBrainAdapter(config)
    dataset = SliceDataset(config)
    features, distances, raw_rows = {}, defaultdict(list), []
    for row in rows:
        sources, _, _ = dataset.case(row)
        target = row["target_modality"]
        predictions = [adapter.predict({s: image}, target) for s, image in sources.items()]
        raw = relative_scores(np.stack(predictions))
        for source, image in sources.items():
            features[(row["subject_id"], row["slice_k"], source)] = unary_features(image).tolist()
        distances[target + "|" + str(len(sources))].extend(map(float, raw))
        raw_rows.append(dict(case_id=row["case_id"], subject_id=row["subject_id"],
                             target=target, k=len(sources), raw_relational=raw.tolist()))
    by_modality = defaultdict(list)
    for (_, _, source), values in features.items():
        by_modality[source].append(values)
    unary = {}
    for modality, values in sorted(by_modality.items()):
        matrix = np.stack([np.asarray(value, dtype=np.float64) for value in values])
        if len(matrix) < 2:
            raise ValueError("at least two unique clean images per modality are required")
        unary[modality] = dict(mean=matrix.mean(axis=0).tolist(), std=np.maximum(matrix.std(axis=0), 1e-6).tolist())
    relational = {key: dict(median=float(np.median(values)),
                            mad=float(np.median(np.abs(np.asarray(values) - np.median(values)))),
                            n_sources=len(values)) for key, values in distances.items()}
    result = dict(unary=unary, relational=relational, patient_ids=sorted(cohorts["train"]),
                  n_patients=len(cohorts["train"]), n_cases=len(rows),
                  features=[dict(patient=p, slice=k, source=s, features=v) for (p, k, s), v in features.items()],
                  raw_relational=raw_rows)
    write_json(artifact(config, "calibration"), result)
    print(f"Calibrated on {len(rows)} clean cases from {len(cohorts['train'])} training patients.")
    return result


def main(argv=None):
    calibrate(load_config(argv, __doc__))


if __name__ == "__main__":
    main()
