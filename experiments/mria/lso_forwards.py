"""K squared target-free forwards and their source-level analysis inputs.

The nested lso/pseudo_effects/utility/evidence schema feeds
results/lso_decomposition/mria_lso_evaluation.json and the selected-checkpoint
policy tables under results/checkpoints_mixtures/selected_checkpoints/.
"""
from __future__ import annotations

import csv
import hashlib
import json

import numpy as np

from .cases import CaseLoader, clean_key, family, iter_cases, levels
from .common import checkpoint_path, configure, output, parser, read_json
from .evidence import set_relative_scores, unary_features, unary_score
from .intervene import outcomes
from .metrics import checkpoint_metrics, difference, metric_bundle, quality
from .model import Predictor


def pseudo_scores(predict, src, metric=metric_bundle):
    """Uses only observed sources; there is deliberately no target argument."""
    names = list(src)
    if len(names) < 3:
        raise ValueError('LSO is undefined at K=2: leave-two-out would have empty input.')
    effects, single, pairs = {i: {} for i in names}, {i: {} for i in names}, {}
    for j in names:
        rest = [i for i in names if i != j]
        mask = src[j] > 0
        pairs[j] = quality(metric(predict({i: src[i] for i in rest}, j), src[j], mask))
        for i in rest:
            single[i][j] = quality(metric(predict({k: src[k] for k in rest if k != i}, j), src[j], mask))
            effects[i][j] = difference(single[i][j], pairs[j])
    lso = {i: {m: float(np.median([effect[m] for effect in effects[i].values()]))
               for m in next(iter(pairs.values()))} for i in names}
    return dict(lso=lso, pseudo_effects=effects, pair_metrics=pairs, pseudo_keep=pairs, pseudo_single=single)


def evaluate(predict, row, loader, unary, severity=1., clean_only=False, metric=metric_bundle):
    _, _, src = loader.load(row, severity, clean_only)
    scores = pseudo_scores(predict, src, metric)
    target = row['target_modality']
    relative = set_relative_scores(np.stack([predict({s: src[s]}, target) for s in src]))
    evidence = {s: dict(unary=unary_score(unary_features(src[s]), unary[s]), relational=float(relative[i]))
                for i, s in enumerate(src)}
    result = outcomes(predict, row, loader, severity, clean_only, metric)
    result.update(scores, evidence=evidence, target_access_for_estimator=False,
                  pseudo_mask='observed pseudo-target > 0')
    if clean_only:
        spec = [row['subject_id'], row['slice_k'], target, row['input_modalities']]
        result.update(clean_key=hashlib.sha256(json.dumps(spec, separators=(',', ':')).encode()).hexdigest(),
                      representative_case_id=row['case_id'])
    return result


def run(cfg, clean=False):
    predict = Predictor(checkpoint_path(cfg), cfg['device'], cfg.get('threads', 4))
    loader = CaseLoader(cfg)
    unary = read_json(output(cfg, 'manifests', 'unary_reference.json'))
    suffix = f"{cfg['seed']}_{cfg.get('endpoint', 'original')}"
    path = output(cfg, 'per_case', ('clean_lso_' if clean else 'lso_') + suffix + '.jsonl')
    path.parent.mkdir(parents=True, exist_ok=True)
    table_path = path.with_suffix('.csv')
    columns = ['case_id', 'subject_id', 'slice_k', 'seed', 'endpoint', 'family', 'severity',
               'target', 'source', 'source_position', 'designated', 'U', 'H', 'V', 'U_hat',
               'U_psnr', 'U_hat_psnr', 'unary', 'relational', 'own_source_residual']
    seen = set()
    with path.open('w', encoding='utf-8') as handle, table_path.open('w', newline='', encoding='utf-8') as table:
        writer = csv.DictWriter(table, fieldnames=columns)
        writer.writeheader()
        for row in iter_cases(cfg, k=3):
            if clean and clean_key(row) in seen:
                continue
            seen.add(clean_key(row))
            for severity in ([0.] if clean else levels(row)):
                metric = metric_bundle if cfg.get('endpoint', 'original') == 'original' else checkpoint_metrics
                r = evaluate(predict, row, loader, unary, severity, clean, metric)
                r.update(seed=cfg['seed'], endpoint=cfg.get('endpoint', 'original'))
                handle.write(json.dumps(r, allow_nan=False) + '\n')
                for i, source in enumerate(r['sources']):
                    writer.writerow(dict(case_id=r['case_id'], subject_id=r['subject_id'], slice_k=r['slice_k'],
                        seed=r['seed'], endpoint=r['endpoint'], family=r['family'], severity=r['severity'],
                        target=r['target'], source=source, source_position=i,
                        designated=int(not clean and source == r['designated_source']),
                        U=r['utility'][source]['ssim_brain'], H=r['H'][source]['ssim_brain'], V=r['V'][source]['ssim_brain'],
                        U_hat=r['lso'][source]['ssim_brain'], U_psnr=r['utility'][source]['psnr_brain'],
                        U_hat_psnr=r['lso'][source]['psnr_brain'], **r['evidence'][source],
                        own_source_residual=1-r['pair_metrics'][source]['ssim_brain']))
    return path


def main():
    p = parser(__doc__)
    p.add_argument('--clean', action='store_true', help='Unique uncorrupted cases for mixture/residual analyses.')
    args = p.parse_args()
    print(run(configure(args), clean=args.clean))


if __name__ == '__main__':
    main()
