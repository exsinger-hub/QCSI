"""Input-only evidence channels used by the MRI-A and CodeBrain analyses.

Unary evidence is built from gradient energy, foreground intensity quantiles,
and foreground fraction.  References are fit on clean training inputs only.
Relational evidence is singleton-reconstruction SSIM disagreement: MRI-A
uses the raw score and CodeBrain uses a clean-training median/MAD scale.  The
per-case table may contain the already computed ``unary`` and ``relational``
scores; raw arrays/features are supported for a standalone rerun.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

from .common import (
    POLICY_METRIC,
    add_config_args,
    config_from_args,
    input_path,
    json_dump,
    load_cases,
    metric_value,
    output_path,
)
from .stats import patient_auc


UNARY_FEATURE_NAMES = (
    "gradient_energy",
    "foreground_q05",
    "foreground_q25",
    "foreground_q50",
    "foreground_q75",
    "foreground_q95",
    "foreground_fraction",
)


@dataclass(frozen=True)
class UnaryReference:
    mean: np.ndarray
    scale: np.ndarray
    n: int
    source: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(UNARY_FEATURE_NAMES),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "n": int(self.n),
            "source": self.source,
        }


def _as_array(value: Any) -> np.ndarray | None:
    if isinstance(value, Mapping):
        for key in ("array", "image", "values", "data"):
            if key in value:
                value = value[key]
                break
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return arr if arr.ndim >= 1 and arr.size > 2 and np.isfinite(arr).all() else None


def unary_features(source: Any, foreground: Any | None = None) -> dict[str, float]:
    """Compute the seven scalar unary features from one source image."""

    arr = _as_array(source)
    if arr is None:
        raise ValueError("raw unary features require a finite numeric source array")
    x = arr.reshape(-1)
    if foreground is None:
        mask = x > 0
    else:
        mask = np.asarray(foreground, dtype=bool).reshape(-1)
        if len(mask) != len(x):
            raise ValueError("foreground mask and source have different sizes")
    fg = x[mask]
    if fg.size == 0:
        fg = np.asarray([0.0])
    # The original case-feature implementation uses mean squared finite differences;
    # this is equivalent to gradient energy on a two-dimensional image.
    if arr.ndim >= 2:
        gx = np.diff(arr, axis=-1).reshape(-1)
        gy = np.diff(arr, axis=-2).reshape(-1)
        grad = float((np.mean(gx * gx) + np.mean(gy * gy)) / 2.0)
    else:
        grad = float(np.mean(np.diff(x) ** 2)) if len(x) > 1 else 0.0
    vals = [
        grad,
        *np.quantile(fg, [0.05, 0.25, 0.50, 0.75, 0.95]).tolist(),
        float(np.mean(mask)),
    ]
    return dict(zip(UNARY_FEATURE_NAMES, map(float, vals)))


def fit_unary_reference(features: Iterable[Mapping[str, float]], *, source: str = "clean_training") -> UnaryReference:
    mat = np.asarray([[float(f[k]) for k in UNARY_FEATURE_NAMES] for f in features], dtype=float)
    if mat.ndim != 2 or mat.shape[0] == 0:
        raise ValueError("at least one clean input is needed for a unary reference")
    mean = mat.mean(axis=0)
    scale = mat.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return UnaryReference(mean, scale, mat.shape[0], source)


def unary_score(features: Mapping[str, float], reference: UnaryReference) -> float:
    """Return the mean standardized unary evidence score."""

    z = np.asarray([float(features[k]) for k in UNARY_FEATURE_NAMES])
    return float(np.mean((z - reference.mean) / reference.scale))


def calibrate_relational(raw: Iterable[float], reference: Mapping[str, float] | None = None) -> np.ndarray:
    """Apply CodeBrain's clean-training median/MAD calibration."""

    x = np.asarray(list(raw), dtype=float)
    if reference is None:
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med)))
    else:
        med = float(reference["median"])
        mad = float(reference["mad"])
    return (x - med) / max(1.4826 * mad, 1e-6)


def set_relative_scores(singleton_ssim: np.ndarray, *, clean_reference: Mapping[str, float] | None = None, calibrated: bool = False) -> np.ndarray:
    """Convert singleton SSIM values to disagreement scores.

    Higher disagreement means less consistent with the other sources.  The
    score is ``1 - singleton SSIM``; positive affine transformations are
    intentionally not applied because the published MRI-A channel is raw.
    """

    s = np.asarray(singleton_ssim, dtype=float)
    raw = 1.0 - s
    if calibrated:
        return calibrate_relational(raw, clean_reference)
    return raw


def _fallback_unary_reference(cases: list[Mapping[str, Any]]) -> UnaryReference:
    all_features = []
    for row in cases:
        if str(row.get("condition", "corrupt")) != "clean":
            continue
        for source in row["sources"]:
            ev = row["evidence"][source]
            if all(k in ev for k in UNARY_FEATURE_NAMES):
                all_features.append({k: ev[k] for k in UNARY_FEATURE_NAMES})
            elif "unary_features" in row and source in row["unary_features"]:
                all_features.append(row["unary_features"][source])
    if all_features:
        return fit_unary_reference(all_features, source="case_table_clean_fallback")
    # M1 already emits standardized unary scores.  A zero/one identity
    # reference preserves those scores when raw clean training arrays are not
    # part of the frozen table.
    return UnaryReference(np.zeros(len(UNARY_FEATURE_NAMES)), np.ones(len(UNARY_FEATURE_NAMES)), 0, "stored_scores")


def extract_evidence(
    cases: list[Mapping[str, Any]],
    *,
    model: str,
    unary_reference: UnaryReference | None = None,
    relational_reference: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return flattened source rows and fitted-reference metadata."""

    if unary_reference is None:
        unary_reference = _fallback_unary_reference(cases)
    rows: list[dict[str, Any]] = []
    raw_relational: list[float] = []
    for case in cases:
        for source in case["sources"]:
            ev = case["evidence"][source]
            raw = float(ev["relational"])
            raw_relational.append(raw)
    if model == "codebrain" and relational_reference is None:
        clean_values = [
            float(c["evidence"][s].get("relational_clean", c["evidence"][s]["relational"]))
            for c in cases
            for s in c["sources"]
            if str(c.get("condition", "corrupt")) == "clean"
        ]
        if clean_values:
            arr = np.asarray(clean_values)
            med = float(np.median(arr))
            relational_reference = {"median": med, "mad": float(np.median(np.abs(arr - med))), "n": int(len(arr))}
    for case in cases:
        for source in case["sources"]:
            ev = case["evidence"][source]
            unary = ev.get("unary")
            if unary is None:
                if "unary_features" in case and source in case["unary_features"]:
                    unary = unary_score(case["unary_features"][source], unary_reference)
                elif all(k in ev for k in UNARY_FEATURE_NAMES):
                    unary = unary_score({k: ev[k] for k in UNARY_FEATURE_NAMES}, unary_reference)
                elif "inputs" in case and source in case["inputs"]:
                    unary = unary_score(unary_features(case["inputs"][source]), unary_reference)
                else:
                    raise ValueError(f"case {case['case_id']} lacks stored unary score or raw source features")
            relational = float(ev["relational"])
            if model == "codebrain" and relational_reference is not None and not ev.get("relational_is_calibrated", False):
                relational = float(calibrate_relational([relational], relational_reference)[0])
            rows.append({
                "case_id": case["case_id"],
                "subject_id": case["subject_id"],
                "family": case["family"],
                "severity": float(case["severity"]),
                "target": case.get("target", "target"),
                "source": source,
                "designated": bool(source == case["designated_source"]),
                "unary": float(unary),
                "relational": float(relational),
                "combined": float(unary) + float(relational),
                "utility": metric_value(case["utility"][source], POLICY_METRIC),
                "lso": metric_value(case["lso"][source], POLICY_METRIC),
            })
    return {
        "rows": rows,
        "unary_reference": unary_reference.as_dict(),
        "relational_reference": relational_reference,
        "model": model,
        "standardization": "clean training reference for unary; CodeBrain relational median/MAD; MRI-A raw relational",
    }


def main() -> None:
    import argparse

    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = config_from_args(args)
    models = (args.model or cfg.get("model") or "both")
    models = ("mria", "codebrain") if models == "both" else (models,)
    for model in models:
        cases = load_cases(input_path(cfg, model), model=model)
        result = extract_evidence(cases, model=model)
        rows = result.pop("rows")
        labels = np.asarray([float(r["utility"]) > float(cfg["analysis"]["delta"]) for r in rows])
        ids = [r["subject_id"] for r in rows]
        result["n_rows"] = len(rows)
        result["n_patients"] = len(set(ids))
        result["benefit_auc"] = {
            name: patient_auc(ids, labels, [r[name] for r in rows], draws=int(cfg["analysis"]["bootstrap_draws"]), seed=int(cfg["analysis"]["bootstrap_seed"]))
            for name in ("unary", "relational", "combined")
        }
        json_dump(output_path(cfg, "policy", f"{model}_evidence.json"), result)


if __name__ == "__main__":
    main()

