"""Convert the official BraTS 2023 MEN/MET NIfTI volumes into the prepared slice layout.

Thin wrapper around ``experiments/prepare_brats_slices.py`` that reads ``data.raw_root`` and
``data.root`` from the experiment configuration and converts the patients listed in
``configs/patients.json``.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import prepare_brats_slices as conv
from .common import configure, parser


def patient_ids(cfg):
    groups = json.loads(Path(cfg['data']['patients']).read_text())
    ids = set()
    for value in groups.values():
        if isinstance(value, list):
            ids.update(v for v in value if isinstance(v, str) and v.startswith('BraTS-'))
        elif isinstance(value, dict):
            for inner in value.values():
                if isinstance(inner, list):
                    ids.update(v for v in inner if isinstance(v, str) and v.startswith('BraTS-'))
    return sorted(ids)


def prepare(cfg, workers=8):
    raw = [Path(p) for p in (cfg['data']['raw_root'] if isinstance(cfg['data']['raw_root'], list) else [cfg['data']['raw_root']])]
    volumes = conv.find_volumes(raw)
    wanted = patient_ids(cfg)
    missing = [p for p in wanted if p not in volumes]
    if missing:
        raise SystemExit(f'{len(missing)} patients from {cfg["data"]["patients"]} not found under {raw}, e.g. {missing[:3]}')
    out = Path(cfg['data']['root'])
    jobs = [(p, volumes[p], out, False) for p in wanted]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(conv.convert_patient, jobs, chunksize=4))
    return len(jobs)


def main():
    args = parser(__doc__).parse_args()
    cfg = configure(args)
    print(f'converted {prepare(cfg)} patients into {cfg["data"]["root"]}')


if __name__ == '__main__':
    main()
