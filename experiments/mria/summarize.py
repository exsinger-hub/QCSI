"""Compact cell and latency summaries; no learned policies are fitted here.

Matching schemas:
results/checkpoints_mixtures/mria/A2_mria_21_74000_families_cells.json
results/checkpoints_mixtures/mria/A1_mria_21_original_cells.json
results/checkpoints_mixtures/mria/A1_mria_21_original_latency.json
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from .common import configure, output, parser, read_json, read_rows, write_json


@lru_cache(maxsize=8)
def bootweights(patients, draws=10000, seed=2027):
    rng = np.random.default_rng(seed)
    labels = np.array([p.split('-')[1] for p in patients])
    weights = np.zeros((draws, len(patients)))
    for label in sorted(set(labels)):
        ix = np.flatnonzero(labels == label)
        selected = ix[rng.integers(0, len(ix), size=(draws, len(ix)))]
        np.add.at(weights, (np.repeat(np.arange(draws), len(ix)), selected.ravel()), 1)
    return weights


def summary(ids, values, draws=10000, seed=2027):
    ids, values = np.asarray(ids), np.asarray(values, dtype=float)
    patients, index = np.unique(ids, return_inverse=True)
    if not len(patients) or not np.isfinite(values).all():
        raise ValueError('Summary requires nonempty, finite observations.')
    if values.ndim == 1:
        values = values[:, None]
    pv = np.column_stack([np.bincount(index, weights=v)/np.bincount(index) for v in values.T])
    dist = bootweights(tuple(patients), draws, seed) @ pv / len(patients)
    result = []
    for j in range(values.shape[1]):
        ci = np.quantile(dist[:, j], [.025, .975]).tolist()
        result.append(dict(estimate=float(pv[:, j].mean()), ci95=ci, n_patients=len(patients), n_rows=len(ids),
                           classification='positive' if ci[0] > 0 else 'negative' if ci[1] < 0 else 'inconclusive'))
    return result


def summarize_rows(rows, **bootstrap):
    good = [r for r in rows if r.get('status', 'COMPLETE') == 'COMPLETE']
    result = dict(n_rows=len(good), n_rows_original=len(rows), n_unreachable=len(rows)-len(good),
                  n_patients=len({r['patient'] for r in good}), n_patients_original=len({r['patient'] for r in rows}))
    if not good:
        return dict(result, status='UNREACHABLE', classification='inconclusive')
    fields = [(q, m) for q in ('U', 'H', 'V', 'keep', 'clean', 'drop')
              for m in ('ssim_brain', 'psnr_brain', 'ssim_whole', 'psnr_whole') if m in good[0][q]]
    stats = summary([r['patient'] for r in good], [[r[q][m] for q, m in fields] for r in good], **bootstrap)
    for (q, m), value in zip(fields, stats):
        result.setdefault(q, {})[m] = value
    if 'achieved_snr_db' in good[0]:
        result['achieved_snr_db'] = summary([r['patient'] for r in good], [r['achieved_snr_db'] for r in good], **bootstrap)[0]
    return dict(result, status='COMPLETE', classification=result['U']['ssim_brain']['classification'])


def cellkey(row):
    if 'target_snr_db' in row:
        return f"snr={row['target_snr_db']:g}"
    if 'sigma' in row:
        return f"sigma={row['sigma']:g}"
    return f"{row['family']}={row['severity']:g}"


def metadata(path):
    # Embedded raw-file checksum retains compatibility with the reference JSON schema.
    return dict(status='COMPLETE', utc=datetime.now(timezone.utc).isoformat(),
                raw_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def aggregate(path, **bootstrap):
    groups = defaultdict(list)
    for row in read_rows(path):
        base, pos = cellkey(row), row.get('position', 0)
        groups[f'{base}|position={pos}|overall'].append(row)
        if row.get('status') != 'UNREACHABLE':
            groups[f'{base}|position={pos}|source={row["source"]}|target={row["target"]}|K={row["k"]}'].append(row)
    cells = {k: summarize_rows(v, **bootstrap) for k, v in groups.items()}
    return dict(metadata(path), raw=str(path),
                bootstrap=dict(draws=bootstrap.get('draws', 10000), seed=bootstrap.get('seed', 2027),
                               unit='patient', paired=True, strata='MEN/MET for BraTS; all for IXI'),
                cells=cells, primary_cells=[k for k in cells if k.endswith('|overall')])


def aggregate_latency(path, **bootstrap):
    raw = read_json(path)
    groups = defaultdict(list)
    for row in raw['samples']:
        groups[f"{row['policy']}|K={row['k']}"].append(row)
    result = dict(metadata(path), gpu=raw['gpu'], torch=raw['torch'], cuda=raw['cuda'], groups={}, paired={})
    for name, rows in groups.items():
        fields = [k for k in rows[0] if k.endswith('_ms')]
        ids = np.array([r['patient'] for r in rows])
        patients, index = np.unique(ids, return_inverse=True)
        weights = bootweights(tuple(patients), **bootstrap)
        means = summary(ids, [[r[f] for f in fields] for r in rows], **bootstrap)
        metrics = {}
        for key, mean in zip(fields, means):
            pv = np.bincount(index, weights=[r[key] for r in rows])/np.bincount(index)
            dist = np.array([np.median(np.repeat(pv, w.astype(int))) for w in weights])
            metrics[key] = dict(mean=mean, median_patient_mean=dict(estimate=float(np.median(pv)),
                                ci95=np.quantile(dist, [.025, .975]).tolist(), n_patients=len(patients), n_rows=len(rows)))
        result['groups'][name] = dict(metrics=metrics, forwards=rows[0]['forwards'], precision=rows[0]['precision'],
                                     batch_size=1, repetitions_per_patient=len(rows)//len(patients),
                                     warmup=rows[0]['warmup_repetitions'])
    for k in (2, 3):
        for left, right in [('relational', 'keep_all'), ('LSO', 'relational')]:
            if f'{left}|K={k}' not in groups or f'{right}|K={k}' not in groups:
                continue
            a = {(r['patient'], r['repetition']): r for r in groups[f'{left}|K={k}']}
            b = {(r['patient'], r['repetition']): r for r in groups[f'{right}|K={k}']}
            if a.keys() != b.keys():
                raise ValueError('Latency arms must have paired patients and repetitions.')
            result['paired'][f'{left}_minus_{right}|K={k}'] = summary(
                [p[0] for p in a], [a[p]['device_forward_ms']-b[p]['device_forward_ms'] for p in a], **bootstrap)[0]
    return result


def main():
    p = parser(__doc__)
    p.add_argument('--kind', choices=['families', 'noise', 'latency'], default='families')
    p.add_argument('--input')
    args = p.parse_args()
    cfg = configure(args)
    suffix = f"{cfg['seed']}_{cfg.get('endpoint', 'original')}"
    extension = '.json' if args.kind == 'latency' else '.jsonl'
    path = Path(args.input) if args.input else output(cfg, 'per_case', args.kind+'_'+suffix+extension)
    func = aggregate_latency if args.kind == 'latency' else aggregate
    result = func(path, **cfg['bootstrap'])
    dest = output(cfg, 'summaries', args.kind+'_'+suffix+'.json')
    write_json(dest, result)
    print(dest)


if __name__ == '__main__':
    main()
