"""YAML configuration shared by the standalone CodeBrain entry points."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import yaml


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(json.dumps(value, allow_nan=False) + "\n")


@contextmanager
def row_writer(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        yield lambda row: handle.write(json.dumps(row, allow_nan=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(config, name):
    """All filenames are configured relative to the output directory."""
    relative = Path(config["files"][name])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"files.{name} must stay inside out")
    return Path(config["out"]) / relative


def load_config(argv=None, description=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True)
    for flag in ("data-root", "out", "device", "codebrain-root", "checkpoint", "cohort-file"):
        parser.add_argument("--" + flag)
    parser.add_argument("--position", type=int, choices=(0, 1))
    parser.add_argument("--limit-cases", type=int)
    args = parser.parse_args(argv)
    with Path(args.config).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("config must be a YAML mapping")
    for key in ("data_root", "out", "device", "codebrain_root", "checkpoint", "cohort_file"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.position is not None:
        config["positions"] = [args.position]
    if args.limit_cases is not None:
        if args.limit_cases < 1:
            parser.error("--limit-cases must be positive")
        config["limit_cases"] = args.limit_cases
    return config


def evaluation_cases(config):
    rows = list(read_rows(artifact(config, "manifest")))
    limit = config.get("limit_cases")
    return rows if limit is None else rows[:int(limit)]
