"""Construct the MRI-A grid and clean image sets used by every intervention."""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import numpy as np

from .case_grid import (MODALITIES, _attach_swap_donors, build_case_grid,
                        build_visible_control_grid, select_slice_roles)
from .common import configure, output, parser, read_json, read_rows, write_json, write_rows
from .corruptions import apply_hidden_anomaly, apply_visible_control
from .data import complete_slices
from .evidence import fit_unary_reference, unary_features
from .slices import SliceIndex, load_slice


def build(cfg):
    groups = read_json(cfg['data']['patients'])
    cohort = read_json(output(cfg, 'manifests', 'cohort.json'))
    index = SliceIndex(cfg['data']['root'], MODALITIES, cfg['data'].get('split', 'train'),
                       cfg['data'].get('layout', 'mod_split'))
    slices = complete_slices(index)
    roles = {}
    for subject in cohort['subjects']:
        segroot = Path(cfg['data']['root']) / 'seg' / cfg['data'].get('split', 'train')
        areas = {k: int(np.count_nonzero(np.load(segroot / f'{subject}_seg_slice_{k:03d}.npy', allow_pickle=False)))
                 for k in slices[subject]}
        roles[subject] = select_slice_roles(slices[subject], areas)
    if cfg['cases'].get('expected_roles'):
        expected = read_json(cfg['cases']['expected_roles'])
        for subject in cohort['subjects']:
            if roles[subject] != expected[subject]:
                raise ValueError(f'Published slice selection differs for {subject}; check preprocessing.')
    core, visible = [], []
    # Original recipients precede additions, preserving the archived row order.
    for subjects in (cohort['original'], cohort['added']):
        if not subjects:
            continue
        group_slices = {s: slices[s] for s in subjects}
        rows = build_case_grid(subject_slices=group_slices, modalities=MODALITIES, slice_roles=roles)
        rows = [r for r in rows if r['k_inputs'] in cfg['cases'].get('k_inputs', [3])]
        # The original salt is stored as bytes to keep its historical identifier opaque.
        salt = bytes.fromhex(cfg['cases']['salt_hex']).decode('ascii')
        rows, _ = _attach_swap_donors(rows, index=index, subject_slices=slices,
                                     calibration=groups['calibration'], salt=salt)
        core.extend(rows)
        visible.extend(build_visible_control_grid(subject_slices=group_slices, modalities=MODALITIES,
                       slice_roles=roles, image_size=cfg['data'].get('image_size', 256),
                       dropout_side=cfg['cases'].get('dropout_side', 64)))
    write_rows(output(cfg, 'manifests', 'core.jsonl'), core)
    write_rows(output(cfg, 'manifests', 'continuity.jsonl'), visible)
    values = {m: [] for m in MODALITIES}
    for subject in groups['calibration']:
        k = slices[subject][len(slices[subject]) // 2]
        for m in MODALITIES:
            values[m].append(unary_features(load_slice(index.index[(subject, k)][m])))
    write_json(output(cfg, 'manifests', 'unary_reference.json'), fit_unary_reference(values))
    write_json(output(cfg, 'manifests', 'slice_roles.json'), roles)
    return dict(core=len(core), continuity=len(visible), patients=len(roles))


def iter_cases(cfg, *, k=None):
    n = 0
    for role in ('core', 'continuity'):
        for row in read_rows(output(cfg, 'manifests', role + '.jsonl')):
            if k is not None and row['k_inputs'] != k:
                continue
            if cfg.get('limit') is not None and n >= cfg['limit']:
                return
            yield row
            n += 1


def levels(row):
    return [.25, .5, .75, 1.] if row.get('control_family') in ('noise', 'motion', 'bias') else [1.]


def family(row):
    return row.get('anomaly_family') or row.get('control_family') or 'clean'


def clean_key(row):
    return (row['subject_id'], int(row['slice_k']), row['target_modality'], tuple(row['input_modalities']))


class CaseLoader:
    def __init__(self, cfg):
        self.index = SliceIndex(cfg['data']['root'], MODALITIES, cfg['data'].get('split', 'train'),
                                cfg['data'].get('layout', 'mod_split'))
        self.image_size = cfg['data'].get('image_size', 256)

    @lru_cache(maxsize=64)
    def arrays(self, subject, k):
        paths = self.index.index[(subject, int(k))]
        arrays = {m: load_slice(paths[m]) for m in MODALITIES}
        for m, array in arrays.items():
            if array.shape != (self.image_size, self.image_size) or not np.isfinite(array).all():
                raise ValueError(f'Invalid prepared slice: {subject}, {k}, {m}.')
        return arrays

    def load(self, row, severity=1., clean_only=False):
        allclean = self.arrays(row['subject_id'], row['slice_k'])
        clean = {m: allclean[m].copy() for m in row['input_modalities']}
        src = {m: a.copy() for m, a in clean.items()}
        if not clean_only:
            designated = row['designated_source']
            varied = copy.deepcopy(row)
            if row.get('anomaly_family'):
                donor = None
                if row['anomaly_family'] == 'subject_swap':
                    donor = self.arrays(row['donor_subject_id'], row['donor_slice_k'])[row['donor_modality']]
                src[designated] = apply_hidden_anomaly(clean[designated], varied, donor)
            else:
                if row['control_family'] in ('noise', 'motion', 'bias'):
                    varied['control_params'] = {'severity': float(severity)}
                src[designated] = apply_visible_control(clean[designated], varied)
        return allclean, clean, src


def main():
    print(build(configure(parser(__doc__).parse_args())))


if __name__ == '__main__':
    main()
