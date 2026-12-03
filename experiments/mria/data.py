"""Prepare patient-disjoint joint-target manifests from normalized BraTS slices.

Training inputs are clean; no augmentation or additional normalization is applied.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import canonical_patient, configure, output, parser, read_json, read_rows, write_json, write_rows
from .slices import SliceIndex, load_slice
from .training_cases import build_train_target_cases, build_dev_target_cases


def complete_slices(index):
    result = {}
    for (subject, k), paths in index.index.items():
        if set(index.modalities).issubset(paths):
            result.setdefault(subject, []).append(k)
    return {s: sorted(set(ks)) for s, ks in result.items()}


def select_cohort(groups, additions_per_cohort=100):
    """Original 24 plus hash-ranked 100 MEN and 100 MET, excluding all development patients."""
    forbidden = {canonical_patient(p) for k in ('train_fit', 'dev') for p in groups[k]}
    eligible = groups['eligible_additions']
    if len({canonical_patient(p) for p in eligible}) != len(eligible):
        raise ValueError('Eligible additions include repeated patient sessions.')
    if forbidden & {canonical_patient(p) for p in eligible}:
        raise ValueError('Eligible additions overlap training/development patients.')
    added = []
    for cohort in ('MEN', 'MET'):
        pool = [p for p in eligible if f'-{cohort}-' in p]
        ranked = sorted(pool, key=lambda p: (
            hashlib.sha256(f'n3-brats-large-v1|{cohort}|{canonical_patient(p)}'.encode()).hexdigest(), p))
        if len(ranked) < additions_per_cohort:
            raise ValueError(f'Insufficient {cohort} patients.')
        added.extend(ranked[:additions_per_cohort])
    original = sorted(groups['original_evaluation'])
    subjects = sorted(original + added)
    if len(subjects) != len({canonical_patient(p) for p in subjects}):
        raise ValueError('Evaluation patients repeat across sessions.')
    if {canonical_patient(p) for p in groups['train_fit']} & {canonical_patient(p) for p in subjects}:
        raise ValueError('Training/evaluation patient overlap.')
    return dict(original=original, added=sorted(added), subjects=subjects)


def prepare_manifests(cfg):
    groups = read_json(cfg['data']['patients'])
    cohort = select_cohort(groups, cfg['cases'].get('additions_per_cohort', 100))
    idx = SliceIndex(cfg['data']['root'], cfg['data']['modalities'],
                     cfg['data'].get('split', 'train'), cfg['data'].get('layout', 'mod_split'))
    slices = complete_slices(idx)
    required = set(groups['train_fit'] + groups['dev'] + cohort['subjects'])
    missing = required - set(slices)
    if missing:
        raise ValueError(f'Missing prepared four-contrast patients: {sorted(missing)[:8]}')
    tr = build_train_target_cases({s: slices[s] for s in groups['train_fit']},
                                 cfg['data']['modalities'], cfg['train']['n_cases'], seed=17)
    dev = [r for r in build_dev_target_cases({s: slices[s] for s in groups['dev']},
                                           cfg['data']['modalities']) if r['scenario'] == 'clean']
    excluded = {canonical_patient(s) for s in groups['train_fit'] + cohort['subjects']}
    val = [r for r in dev if canonical_patient(r['subject_id']) not in excluded]
    write_rows(output(cfg, 'manifests', 'train_fit.jsonl'), tr)
    write_rows(output(cfg, 'manifests', 'development_clean.jsonl'), dev)
    write_rows(output(cfg, 'manifests', 'validation.jsonl'), val)
    write_json(output(cfg, 'manifests', 'cohort.json'), cohort)
    counts = dict(train_patients=len(groups['train_fit']), train_rows=len(tr),
                  development_patients=len(groups['dev']), validation_rows=len(val),
                  validation_patients=len({r['subject_id'] for r in val}),
                  evaluation_patients=len(cohort['subjects']))
    write_json(output(cfg, 'manifests', 'counts.json'), counts)
    return counts


class JointTargetDataset(Dataset):
    def __init__(self, cfg, manifest):
        self.rows = list(read_rows(manifest))
        self.modalities = cfg['data']['modalities']
        self.mod2id = {m: i for i, m in enumerate(self.modalities)}
        self.index = SliceIndex(cfg['data']['root'], self.modalities,
                                cfg['data'].get('split', 'train'), cfg['data'].get('layout', 'mod_split'))
        if any(r['scenario'] != 'clean' or r.get('corruptions') for r in self.rows):
            raise ValueError('Published MRI-A training/validation manifests must be clean.')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        paths = self.index.index[(r['subject_id'], int(r['slice_k']))]
        inputs = np.stack([load_slice(paths[m]) for m in r['input_modalities']])
        targets = np.stack([load_slice(paths[m]) for m in r['target_modalities']])
        return dict(inputs=torch.from_numpy(inputs).unsqueeze(1).float(),
                    input_ids=torch.tensor([self.mod2id[m] for m in r['input_modalities']]).long(),
                    targets=torch.from_numpy(targets).unsqueeze(1).float(),
                    target_ids=torch.tensor([self.mod2id[m] for m in r['target_modalities']]).long(),
                    case_id=r['case_id'], subject_id=r['subject_id'], slice_k=int(r['slice_k']))


def collate(batch):
    return {k: [r[k] for r in batch] for k in batch[0]}


def main():
    p = parser(__doc__)
    args = p.parse_args()
    print(prepare_manifests(configure(args)))


if __name__ == '__main__':
    main()
