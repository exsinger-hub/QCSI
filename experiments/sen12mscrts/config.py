"""YAML configuration and common command-line path overrides."""

import argparse
import copy
import json
from pathlib import Path

import yaml


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--config", required=True, type=Path)
    result.add_argument("--data-root", type=Path)
    result.add_argument("--out", type=Path)
    result.add_argument("--device", help="cpu, cuda, or a torch device string")
    result.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any YAML field, e.g. train.workers=0",
    )
    return result


def load(args):
    with args.config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("The config must be a YAML mapping")
    cfg = copy.deepcopy(cfg)
    for key in ("data_root", "out", "device"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = str(value)
    for assignment in args.set:
        key, separator, value = assignment.partition("=")
        if not separator:
            raise ValueError("--set requires KEY=VALUE")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"Unknown configuration field: {key}")
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def path(cfg, key):
    """Raw/prepared/archive paths are relative to data_root; others to cwd."""
    value = cfg["paths"][key]
    if value is None:
        filenames = {
            "checkpoint": "best.pt",
            "validation_arrays": "eval_val.npz",
            "test_arrays": "eval_test.npz",
        }
        return Path(cfg["out"]) / filenames[key]
    value = Path(value)
    if key in ("raw", "prepared", "archives") and not value.is_absolute():
        return Path(cfg["data_root"]) / value
    return value


def splits(cfg):
    with path(cfg, "splits").open(encoding="utf-8") as stream:
        selected = json.load(stream)["selected"]
    if set(selected) != {"train", "val", "test"}:
        raise ValueError("Splits must contain train, val, and test")
    all_rois = [roi for rows in selected.values() for roi in rows]
    if len(all_rois) != len(set(all_rois)) or any(not x for x in selected.values()):
        raise ValueError("ROI splits must be nonempty, disjoint, and unique")
    for roi in all_rois:
        if Path(roi).is_absolute() or ".." in Path(roi).parts:
            raise ValueError(f"Invalid ROI path: {roi}")
    return selected
