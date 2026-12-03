"""Four-metric family and noise inputs for the checkpoint/mixture comparisons.

summarize.py writes the schema of
results/checkpoints_mixtures/mria/A2_mria_21_74000_families_cells.json.
"""
from __future__ import annotations

import numpy as np

from .cases import CaseLoader, family, iter_cases, levels
from .common import checkpoint_path, configure, output, parser, write_rows
from .metrics import brain_mask, checkpoint_metrics
from .model import Predictor


def noise(a, sigma, seed):
    dtype = a.dtype
    a = np.asarray(a, dtype=np.float32)
    return np.clip(a + np.random.default_rng(seed).normal(0., float(sigma), a.shape).astype(np.float32), 0, 1).astype(dtype)


def snr(a, b, mask):
    a, b = np.asarray(a[mask], np.float64), np.asarray(b[mask], np.float64)
    v = np.mean((a-b)**2)
    return float(10*np.log10(np.mean(a*a)/v)) if v > 0 else float('inf')


def match_snr(a, mask, target, corrupt):
    lo, hi = 0., 1.
    worst = snr(a, corrupt(hi), mask)
    if worst > target+.1:
        return dict(reachable=False, sigma=None, achieved_snr_db=worst, reason='sigma_1_still_above_target')
    for _ in range(40):
        mid = (lo+hi)/2
        s = snr(a, corrupt(mid), mask)
        if abs(s-target) <= .01:
            return dict(reachable=True, sigma=mid, achieved_snr_db=s)
        if s > target:
            lo = mid
        else:
            hi = mid
    return dict(reachable=bool(abs(s-target) <= .1), sigma=mid, achieved_snr_db=s)


def run(cfg, noise_sweep=False):
    predict = Predictor(checkpoint_path(cfg), cfg['device'], cfg.get('threads', 4))
    loader = CaseLoader(cfg)
    def records():
        for row in iter_cases(cfg, k=3):
            if noise_sweep and family(row) != 'noise':
                continue
            allclean, src, _ = loader.load(row, clean_only=True)
            target, designated = row['target_modality'], row['designated_source']
            mask = brain_mask(allclean)
            measure = lambda inputs: checkpoint_metrics(predict(inputs, target), allclean[target], mask)
            clean = measure(src)
            drop = measure({s: a for s, a in src.items() if s != designated})
            cells = [dict(severity=s, family=family(row)) for s in levels(row)]
            if noise_sweep:
                cells = [dict(sigma=s, noise_seed=row['control_seed']) for s in cfg['noise']['sigmas']]
                if designated == 't1n' and target == 't2w':
                    for value in cfg['noise']['snr_db']:
                        matched = match_snr(src[designated], mask, value,
                                            lambda s: noise(src[designated], s, row['control_seed']))
                        cells.append(dict(target_snr_db=value, noise_seed=row['control_seed'], **matched))
            for cell in cells:
                meta = dict(patient=row['subject_id'], case_id=row['case_id'], model='mria', seed=cfg['seed'],
                            endpoint=cfg.get('endpoint', 'original'), source=designated, target=target, k=len(src), **cell)
                # Historical tables pool designated slots under position=0; source records retain their real slot.
                if not cell.get('reachable', True):
                    yield dict(meta, status='UNREACHABLE')
                    continue
                if noise_sweep:
                    bad = dict(src)
                    bad[designated] = noise(src[designated], cell['sigma'], row['control_seed'])
                    meta['achieved_snr_db'] = snr(src[designated], bad[designated], mask)
                else:
                    _, _, bad = loader.load(row, cell['severity'])
                keep = measure(bad)
                yield dict(meta, keep=keep, drop=drop, clean=clean,
                           U={m: drop[m]-keep[m] for m in keep},
                           H={m: clean[m]-keep[m] for m in keep}, V={m: clean[m]-drop[m] for m in keep})
    name = 'noise' if noise_sweep else 'families'
    path = output(cfg, 'per_case', f"{name}_{cfg['seed']}_{cfg.get('endpoint', 'original')}.jsonl")
    write_rows(path, records())
    return path


if __name__ == '__main__':
    p = parser(__doc__)
    p.add_argument('--noise-sweep', action='store_true')
    args = p.parse_args()
    print(run(configure(args), args.noise_sweep))
