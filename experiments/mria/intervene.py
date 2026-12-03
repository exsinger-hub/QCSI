"""Keep-all, label-informed deletion, clean-source addition and counterfactuals.

The family rows feed results/mria/endpoints.json and
results/lso_decomposition/mria_decomposition.json (statistics are separate).
"""
from __future__ import annotations

import itertools

from .cases import CaseLoader, clean_key, family, iter_cases, levels
from .common import checkpoint_path, configure, output, parser, write_rows
from .metrics import brain_mask, difference, metric_bundle, quality
from .model import Predictor


def outcomes(predict, row, loader, severity=1., clean_only=False, metric=metric_bundle):
    allclean, clean, src = loader.load(row, severity, clean_only)
    target, names = row['target_modality'], row['input_modalities']
    truth, mask = allclean[target], brain_mask(allclean)
    measure = lambda inputs: quality(metric(predict(inputs, target), truth, mask))
    keep = measure(src)
    clean_keep = measure(clean)
    drop = {i: measure({k: src[k] for k in names if k != i}) for i in names}
    utility = {i: difference(drop[i], keep) for i in names}
    repaired = {i: clean_keep if i == row['designated_source'] else keep for i in names}
    harm = {i: difference(repaired[i], keep) for i in names}
    value = {i: difference(repaired[i], drop[i]) for i in names}
    return dict(case_id=row['case_id'], subject_id=row['subject_id'], slice_k=row['slice_k'],
                slice_role=row['slice_role'], target=target, sources=names,
                family='clean' if clean_only else family(row), severity=0. if clean_only else severity,
                designated_source=row['designated_source'],
                position=names.index(row['designated_source']),
                keep=keep, drop=drop, clean_keep=clean_keep, utility=utility, H=harm, V=value)


def clean_additions(predict, row, loader):
    allclean, clean, _ = loader.load(row, clean_only=True)
    names, target = row['input_modalities'], row['target_modality']
    truth, mask = allclean[target], brain_mask(allclean)
    metrics = {}
    for n in range(1, len(names)+1):
        for subset in itertools.combinations(names, n):
            metrics[subset] = quality(metric_bundle(predict({s: clean[s] for s in subset}, target), truth, mask))
    for subset, before in metrics.items():
        for added in names:
            if added in subset:
                continue
            expanded = tuple(s for s in names if s in subset or s == added)
            yield dict(subject_id=row['subject_id'], slice_k=row['slice_k'], target=target,
                       sources=list(subset), added_source=added, expanded_sources=list(expanded),
                       before=before, after=metrics[expanded],
                       addition_gain=difference(metrics[expanded], before))


def run(cfg):
    predictor = Predictor(checkpoint_path(cfg), cfg['device'], cfg.get('threads', 4))
    loader = CaseLoader(cfg)
    seed, endpoint = cfg['seed'], cfg.get('endpoint', 'original')
    def records():
        for row in iter_cases(cfg):
            for severity in levels(row):
                yield dict(outcomes(predictor, row, loader, severity), seed=seed, endpoint=endpoint)
    write_rows(output(cfg, 'per_case', f'interventions_{seed}_{endpoint}.jsonl'), records())
    def additions():
        seen = set()
        for row in iter_cases(cfg):
            key = clean_key(row)
            if key in seen:
                continue
            seen.add(key)
            for result in clean_additions(predictor, row, loader):
                yield dict(result, seed=seed, endpoint=endpoint)
    write_rows(output(cfg, 'per_case', f'addition_{seed}_{endpoint}.jsonl'), additions())


if __name__ == '__main__':
    run(configure(parser(__doc__).parse_args()))
