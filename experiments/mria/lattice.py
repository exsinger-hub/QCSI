"""All seven K=3 subsets and the original zero-fill controls.

Rows match the numerical inputs to results/mria/lattice_summary.json and
results/mria/endpoints.json. Extra zero_lattice entries expose every zero-fill
subset; the published zero_fill fields are the three single-source zeroings.
"""
from __future__ import annotations

import numpy as np

from .cases import CaseLoader, family, iter_cases
from .common import checkpoint_path, configure, output, parser, read_json, write_rows
from .evidence import set_relative_scores, unary_features, unary_score
from .metrics import brain_mask, metric_bundle, ssim
from .model import Predictor


def nonempty_subsets(sources):
    return [tuple(sources[i] for i in range(len(sources)) if mask & (1 << i))
            for mask in range(1, 1 << len(sources))]


def subset_key(retained):
    return '+'.join(retained)


def evaluate(predict, row, loader, unary):
    allclean, clean, src = loader.load(row)
    names, target = row['input_modalities'], row['target_modality']
    if len(names) != 3:
        raise ValueError('The published lattice/Shapley comparison requires K=3.')
    truth, mask = allclean[target], brain_mask(allclean)
    predictions, lattice, zero_predictions, zero_lattice = {}, {}, {}, {}
    for subset in nonempty_subsets(names):
        key = subset_key(subset)
        pred = predict({s: src[s] for s in subset}, target)
        predictions[key] = pred
        lattice[key] = dict(retained_sources=list(subset), **metric_bundle(pred, truth, mask))
    full = subset_key(names)
    for subset in nonempty_subsets(names):
        key = subset_key(subset)
        pred = predictions[full] if len(subset) == 3 else predict(
            {s: src[s] if s in subset else np.zeros_like(src[s]) for s in names}, target)
        zero_predictions[key] = pred
        zero_lattice[key] = metric_bundle(pred, truth, mask)
    empty = metric_bundle(predict({s: np.zeros_like(src[s]) for s in names}, target), truth, mask)
    zero_fill, utility, zero_utility, fidelity = {}, {}, {}, {}
    for source in names:
        key = subset_key([s for s in names if s != source])
        zero_fill[source] = zero_lattice[key]
        utility[source] = lattice[full]['loss_brain_ssim']-lattice[key]['loss_brain_ssim']
        zero_utility[source] = lattice[full]['loss_brain_ssim']-zero_fill[source]['loss_brain_ssim']
        delta = np.asarray(zero_predictions[key], np.float64)-np.asarray(predictions[key], np.float64)
        fidelity[source] = dict(zero_vs_remove_ssim=ssim(zero_predictions[key], predictions[key]),
                                zero_vs_remove_mae=float(np.abs(delta).mean()),
                                zero_vs_remove_rmse=float(np.sqrt(np.mean(delta*delta))),
                                abs_utility_gap=abs(zero_utility[source]-utility[source]),
                                loss_zero_minus_loss_remove=zero_fill[source]['loss_brain_ssim']-lattice[key]['loss_brain_ssim'])
    values = {k: -m['loss_brain_ssim'] for k, m in lattice.items()}
    values['empty'] = -empty['loss_brain_ssim']
    shapley = {}
    for source in names:
        others = [s for s in names if s != source]
        marginal = (1/3)*(values[source]-values['empty'])
        for other in others:
            pair = tuple(s for s in names if s in {source, other})
            marginal += (1/6)*(values[subset_key(pair)]-values[other])
        marginal += (1/3)*(values[full]-values[subset_key(others)])
        shapley[source] = float(marginal)
    oracle_key = min(lattice, key=lambda key: (lattice[key]['loss_brain_ssim'], list(lattice).index(key)))
    best_single = min(m['loss_brain_ssim'] for m in lattice.values() if len(m['retained_sources']) in (2, 3))
    selected = lattice[oracle_key]
    oracle = dict(subset=oracle_key, retained_sources=selected['retained_sources'],
                  action={3: 'keep_all', 2: 'single_deletion', 1: 'double_deletion_singleton'}[len(selected['retained_sources'])],
                  loss_brain_ssim=selected['loss_brain_ssim'],
                  gain_over_keep_all=lattice[full]['loss_brain_ssim']-selected['loss_brain_ssim'],
                  extra_gain_over_keep_all_or_single_deletion=best_single-selected['loss_brain_ssim'])
    relative = set_relative_scores(np.stack([predictions[s] for s in names]))
    evidence = {s: dict(unary=unary_score(unary_features(src[s]), unary[s]),
                        relational=float(relative[i]), bad_label=int(s == row['designated_source']))
                for i, s in enumerate(names)}
    severity_rows = []
    if row['analysis_role'] == 'continuity':
        for severity in (.25, .5, .75, 1.):
            supported = family(row) in ('noise', 'motion', 'bias')
            if not supported and severity != 1.:
                severity_rows.append(dict(severity=severity, supported=False,
                                          support_note='regional_dropout is absent from GRIDS; no invented scaling'))
                continue
            if severity == 1.:
                keep = {k: v for k, v in lattice[full].items() if k != 'retained_sources'}
            else:
                _, _, varied = loader.load(row, severity)
                keep = metric_bundle(predict(varied, target), truth, mask)
            dropped = lattice[subset_key([s for s in names if s != row['designated_source']])]
            dropped = {k: v for k, v in dropped.items() if k != 'retained_sources'}
            severity_rows.append(dict(severity=severity, supported=supported, keep_all=keep,
                                      label_informed_deletion=dropped,
                                      deletion_minus_keep={m: dropped[m]-keep[m] for m in ('ssim_whole', 'ssim_brain', 'psnr_brain')}))
    return dict(schema='mria-lattice-v1', role=row['analysis_role'], case_id=row['case_id'],
                subject_id=row['subject_id'], cohort=row['cohort'], family=family(row),
                target_modality=target, sources=names, designated_source=row['designated_source'],
                lattice=lattice, empty_all_zero_reference=empty, zero_fill=zero_fill, zero_lattice=zero_lattice,
                loo_utility=utility, zero_utility=zero_utility, shapley=shapley, oracle=oracle,
                fidelity=fidelity, severity=severity_rows, evidence=evidence,
                clean_full=metric_bundle(predict(clean, target), truth, mask))


def run(cfg):
    predict = Predictor(checkpoint_path(cfg), cfg['device'], cfg.get('threads', 4))
    loader = CaseLoader(cfg)
    unary = read_json(output(cfg, 'manifests', 'unary_reference.json'))
    rows = (dict(evaluate(predict, row, loader, unary), seed=cfg['seed']) for row in iter_cases(cfg, k=3))
    write_rows(output(cfg, 'per_case', f"lattice_{cfg['seed']}_{cfg.get('endpoint', 'original')}.jsonl"), rows)


if __name__ == '__main__':
    run(configure(parser(__doc__).parse_args()))
