"""Shared configuration, input validation, and small analysis helpers.

The analysis package deliberately does not import :mod:`lso`.  The upstream
experiment writers emit one JSON object per line using the ``lso-case-v1``
contract documented in ``README.md``.  This module is the only place where
that contract is parsed, so every analysis step uses the same ordering and
validation rules.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
DEFAULT_CONFIG = PACKAGE_DIR / "configs" / "default.yaml"
METRICS = ("ssim_brain", "psnr_brain", "ssim_whole", "psnr_whole")
POLICY_METRIC = "ssim_brain"
DELTA = 0.002
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 2027

# Fields written by the M1 LSO generators.  ``schema`` is added by the
# public experiment writers; old frozen M1 rows predate it and are normalized
# below without changing any numeric field.
REQUIRED_FIELDS = {
    "case_id",
    "subject_id",
    "family",
    "severity",
    "sources",
    "designated_source",
    "utility",
    "lso",
    "pseudo_effects",
    "evidence",
}
OPTIONAL_FIELDS = {
    "schema",
    "target",
    "target_modality",
    "position",
    "seed",
    "cohort",
    "clean_full",
    "lattice",
    "keep",
    "drop",
    "corrupt_keep",
    "clean",
    "condition",
    "residuals",
    "reconstruction_residuals",
    "inputs",
    "unary_features",
    "clean_reference",
    "metadata",
    "model",
    "decomposition",
    "empty_all_zero_reference",
    "target_access_for_estimator",
    "pseudo_mask",
}


def deep_update(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge a YAML mapping with a small override mapping."""

    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_update(dict(out[key]), value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config and resolve paths relative to the repository root."""

    p = Path(path or DEFAULT_CONFIG)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg = deep_update(cfg, overrides or {})
    cfg.setdefault("analysis", {})
    cfg["analysis"].setdefault("delta", DELTA)
    cfg["analysis"].setdefault("bootstrap_draws", BOOTSTRAP_DRAWS)
    cfg["analysis"].setdefault("bootstrap_seed", BOOTSTRAP_SEED)
    cfg["analysis"].setdefault("folds", 5)
    cfg["analysis"].setdefault("threshold_grid_points", 401)
    cfg["analysis"].setdefault("device", "cpu")
    cfg.setdefault("inputs", {})
    cfg.setdefault("out", str(PACKAGE_DIR / "outputs"))
    cfg.setdefault("data_root", str(REPO_ROOT))
    cfg["_config_path"] = str(p)
    return cfg


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML configuration file")
    parser.add_argument("--data-root", default=None, help="Root used to resolve relative input paths")
    parser.add_argument("--out", default=None, help="Output directory (inside experiments/analysis by default)")
    parser.add_argument("--device", default=None, help="Torch device; analysis statistics are CPU-safe")
    parser.add_argument("--model", choices=("mria", "codebrain", "both"), default=None)
    return parser


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if getattr(args, "data_root", None) is not None:
        overrides["data_root"] = args.data_root
    if getattr(args, "out", None) is not None:
        overrides["out"] = args.out
    if getattr(args, "device", None) is not None:
        overrides.setdefault("analysis", {})["device"] = args.device
    return load_config(args.config, overrides)


def resolve_path(cfg: Mapping[str, Any], value: str | Path) -> Path:
    """Resolve a path using ``data_root`` for relative paths.

    The result is not required to exist; callers can report a useful error
    when a configured input is absent.
    """

    p = Path(value)
    if p.is_absolute():
        return p
    root = Path(str(cfg.get("data_root", REPO_ROOT)))
    if not root.is_absolute():
        root = REPO_ROOT / root
    return (root / p).resolve()


def output_dir(cfg: Mapping[str, Any]) -> Path:
    p = Path(str(cfg.get("out", PACKAGE_DIR / "outputs")))
    if not p.is_absolute():
        p = REPO_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def input_path(cfg: Mapping[str, Any], model: str) -> Path:
    inputs = cfg.get("inputs", {})
    value = inputs.get(model)
    if value is None:
        # A single input is convenient for a smoke test and for a combined
        # table supplied by an outside user.
        value = inputs.get("cases")
    if value is None:
        raise ValueError(f"config.inputs.{model} (or config.inputs.cases) is required")
    return resolve_path(cfg, value)


def _read_json_lines(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: each row must be an object")
            rows.append(row)
    return rows


def _normalize_old_m1(row: dict[str, Any]) -> dict[str, Any]:
    """Add nonnumeric fields missing from frozen M1 rows.

    The original M1 JSONL records use ``subject_id`` and omit a target role;
    target role is unavailable to the estimator, so the public contract uses
    the stable sentinel ``target`` in that case.  This does not alter utility,
    LSO, evidence, or pseudo-target values.
    """

    out = dict(row)
    out.setdefault("schema", "m1-lso-v1")
    if "target" not in out:
        out["target"] = out.get("target_modality", "target")
    return out


def _require_finite(value: Any, where: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _require_finite(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _require_finite(item, f"{where}[{i}]")
    elif isinstance(value, (float, int, np.floating, np.integer)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise ValueError(f"{where} must be finite")


def validate_case(row: Mapping[str, Any], *, line: int | None = None) -> dict[str, Any]:
    """Validate and return one canonical ``lso-case-v1`` record.

    Unknown top-level fields are rejected so a typo cannot silently change an
    analysis.  Optional fields are explicitly listed in ``OPTIONAL_FIELDS``.
    """

    context = f"line {line}" if line is not None else "row"
    row = _normalize_old_m1(dict(row))
    missing = REQUIRED_FIELDS - set(row)
    if missing:
        raise ValueError(f"{context}: missing required fields {sorted(missing)}")
    unknown = set(row) - REQUIRED_FIELDS - OPTIONAL_FIELDS
    if unknown:
        raise ValueError(f"{context}: unknown top-level fields {sorted(unknown)}")
    if row.get("schema") not in {"lso-case-v1", "m1-lso-v1"}:
        raise ValueError(f"{context}: schema must be lso-case-v1")
    sources = row["sources"]
    if not isinstance(sources, list) or len(sources) < 2 or len(set(sources)) != len(sources):
        raise ValueError(f"{context}: sources must be a list of at least two unique names")
    if row["designated_source"] not in sources:
        raise ValueError(f"{context}: designated_source is not in sources")
    for key in ("utility", "lso", "pseudo_effects", "evidence"):
        if not isinstance(row[key], Mapping):
            raise ValueError(f"{context}: {key} must be an object keyed by source")
        missing_sources = set(sources) - set(row[key])
        if key != "pseudo_effects" and missing_sources:
            raise ValueError(f"{context}: {key} missing sources {sorted(missing_sources)}")
    for source in sources:
        if not isinstance(row["utility"].get(source), Mapping):
            raise ValueError(f"{context}: utility[{source!r}] must be a metric object")
        if not isinstance(row["lso"].get(source), Mapping):
            raise ValueError(f"{context}: lso[{source!r}] must be a metric object")
        ev = row["evidence"].get(source)
        if not isinstance(ev, Mapping) or "unary" not in ev or "relational" not in ev:
            raise ValueError(f"{context}: evidence[{source!r}] needs unary and relational")
        if not isinstance(row["pseudo_effects"].get(source, {}), Mapping):
            raise ValueError(f"{context}: pseudo_effects[{source!r}] must be an object")
    _require_finite(row["severity"], f"{context}.severity")
    for key in ("utility", "lso", "pseudo_effects", "evidence", "clean_full", "keep", "drop", "clean", "residuals", "reconstruction_residuals", "decomposition", "empty_all_zero_reference"):
        if key in row:
            _require_finite(row[key], f"{context}.{key}")
    return row


def load_cases(path: str | Path, *, model: str | None = None) -> list[dict[str, Any]]:
    """Load a JSONL case table under the documented input contract."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"input case table does not exist: {p}")
    if p.suffix.lower() != ".jsonl":
        raise ValueError(f"input case table must be JSONL (got {p.name})")
    raw = _read_json_lines(p)
    rows = [validate_case(row, line=i) for i, row in enumerate(raw, 1)]
    if not rows:
        raise ValueError(f"input case table is empty: {p}")
    if model:
        expected = model.lower()
        # The writers may use ``model`` only in metadata; family/position are
        # the reliable row-level identifiers.  Keep this check intentionally
        # light so MRI-A and CodeBrain tables with custom family names work.
        for row in rows:
            row.setdefault("model", expected)
    return rows


def metric_value(metric_obj: Any, metric: str = POLICY_METRIC) -> float:
    """Read a scalar metric from either a metric bundle or a scalar."""

    if isinstance(metric_obj, Mapping):
        if metric in metric_obj:
            return float(metric_obj[metric])
        # Some compact tables use ``ssim`` for CodeBrain's brain support.
        if metric == "ssim_brain" and "masked_ssim" in metric_obj:
            return float(metric_obj["masked_ssim"])
        if metric == "psnr_brain" and "masked_psnr" in metric_obj:
            return float(metric_obj["masked_psnr"])
        raise KeyError(f"metric {metric!r} is absent from {sorted(metric_obj)}")
    return float(metric_obj)


def metric_bundle_value(bundle: Mapping[str, Any], metric: str) -> float | None:
    try:
        return metric_value(bundle, metric)
    except (KeyError, TypeError, ValueError):
        return None


def json_dump(path: str | Path, value: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(p)
    return p


def output_path(cfg: Mapping[str, Any], *parts: str) -> Path:
    p = output_dir(cfg).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def as_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    x = float(value)
    return x if math.isfinite(x) else None


def finite_array(values: Iterable[Any], *, dtype=float) -> np.ndarray:
    arr = np.asarray(list(values), dtype=dtype)
    if not np.isfinite(arr).all():
        raise ValueError("analysis input contains non-finite values")
    return arr

