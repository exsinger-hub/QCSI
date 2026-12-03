"""Configuration and portable output paths for the MRI-A commands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--config', required=True)
    p.add_argument('--data-root')
    p.add_argument('--out')
    p.add_argument('--device')
    p.add_argument('--seed', type=int)
    p.add_argument('--checkpoint')
    p.add_argument('--endpoint', choices=['original', 'fixed', 'secondary'])
    p.add_argument('--limit', type=int, help='Limit inference cases for a local check.')
    return p


def configure(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.data_root is not None:
        cfg['data']['root'] = args.data_root
    for key in ('out', 'device', 'seed', 'checkpoint', 'endpoint', 'limit'):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    return cfg


def output(cfg, *parts):
    return Path(cfg['out']).joinpath(*parts)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_rows(path):
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n')


def checkpoint_path(cfg):
    if cfg.get('checkpoint'):
        return Path(cfg['checkpoint'])
    filename = {'original': f"step_{cfg['train'].get('original_steps', 3000)}.pth",
                'fixed': f"step_{cfg['train'].get('fixed_steps', 74000)}.pth",
                'secondary': 'secondary_best.pth'}[cfg.get('endpoint', 'original')]
    return output(cfg, 'checkpoints', f"seed_{cfg['seed']}", filename)


def canonical_patient(subject):
    return '-'.join(subject.split('-')[:3])
