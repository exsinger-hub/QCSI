"""YAML configuration and command-line overrides, relative to the working directory."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import yaml


def merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path):
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("The YAML configuration must be a mapping")
    parent = cfg.pop("extends", None)
    if parent:
        cfg = merge(load_config(path.parent / parent), cfg)
    return cfg


def parse_config(description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--out")
    parser.add_argument("--device")
    parser.add_argument("--checkpoint")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--endpoint", choices=("3000", "74000"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    for name in ("data_root", "out", "checkpoint"):
        value = getattr(args, name)
        if value is not None:
            cfg["paths"][name] = value
    if args.device:
        cfg["runtime"]["device"] = args.device
    if args.workers is not None:
        cfg["preprocessing"]["workers"] = args.workers
    if args.steps is not None:
        cfg["training"]["max_steps"] = args.steps
        cfg["training"]["fixed_endpoint"] = True
    if args.draws is not None:
        cfg["statistics"]["draws"] = args.draws
    if args.endpoint:
        cfg["budget"]["endpoint"] = args.endpoint
    if cfg["statistics"]["draws"] < 1 or cfg["training"]["max_steps"] < 1:
        raise ValueError("steps and draws must be positive")
    if cfg["preprocessing"]["image_size"] % 16:
        raise ValueError("image_size must be divisible by 16")
    return cfg, args


def data_path(cfg, key):
    return Path(cfg["paths"]["data_root"]) / cfg["paths"][key]


def output_path(cfg, key):
    return Path(cfg["paths"]["out"]) / cfg["paths"][key]
