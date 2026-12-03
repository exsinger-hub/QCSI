"""CPU end-to-end checks on synthetic images; no paper data or external package."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from experiments.mria import cases, checkpoint_eval, data, intervene, lattice, latency, lso_forwards, prepare, replacement, summarize, train
from experiments.mria.common import output, read_json, read_rows, write_json, write_rows
from experiments.mria.metrics import brain_mask, metric_bundle
from experiments.mria.model import Predictor, build_model

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp('pipeline')
    cfg = yaml.safe_load((HERE/'configs/paper.yaml').read_text())
    cfg.update(seed=21, device='cpu', threads=1, out=str(root/'run'))
    cfg['data'].update(root=str(root/'slices'), image_size=32, patients=str(root/'patients.json'))
    cfg['model'].update(channels=32, encoder_width=8, token_dim=16, attention_dim=8)
    cfg['train'].update(n_cases=8, batch_size=2, num_workers=0, max_steps=2, original_steps=2,
                        validate_every=1, log_every=1, fixed_steps=4, minimum_selection_step=2,
                        selection_max_steps=5, patience=2)
    cfg['cases'].update(additions_per_cohort=1, expected_roles=None, dropout_side=8)
    cfg['latency'].update(patients=1, warmup=0, repetitions=1)
    cfg['bootstrap'].update(draws=32)
    cfg['noise'].update(sigmas=[.02, .05], snr_db=[18.])
    men = [f'BraTS-MEN-{i:05d}-000' for i in range(1, 5)]
    met = [f'BraTS-MET-{i:05d}-000' for i in range(1, 5)]
    groups = dict(train_fit=[men[0], met[0]], dev=[men[1], met[1], men[2], met[2]],
                  unused=[men[3], met[3]], original_evaluation=[men[1], met[1]],
                  calibration=[men[2], met[2]], eligible_additions=[men[3], met[3]])
    write_json(cfg['data']['patients'], groups)
    yy, xx = np.mgrid[:32, :32]
    support = (xx-16)**2+(yy-16)**2 < 13**2
    rng = np.random.default_rng(8)
    for subject in men+met:
        for k in range(3):
            for mi, mod in enumerate(cfg['data']['modalities']):
                a = (.2+.5*xx/32+.03*mi+.02*k+rng.normal(0, .015, (32, 32))).astype(np.float32)
                a[~support] = .02 if mod == 't2w' else 0.
                p = Path(cfg['data']['root'])/mod/'train'/f'{subject}_{mod}_slice_{k:03d}.npy'
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, a)
            seg = np.zeros((32, 32), np.uint8)
            seg[12:14+k, 12:14+k] = 1
            p = Path(cfg['data']['root'])/'seg/train'/f'{subject}_seg_slice_{k:03d}.npy'
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, seg)
    config_path = root/'smoke.yaml'
    config_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    counts = data.prepare_manifests(cfg)
    assert counts['train_rows'] == 8 and counts['validation_patients'] == 2
    assert cases.build(cfg) == dict(core=288, continuity=192, patients=4)
    # Preserve one actual constructed case of each family for the inference check.
    selected = []
    for role in ('core', 'continuity'):
        seen = set()
        small = []
        for row in read_rows(output(cfg, 'manifests', role+'.jsonl')):
            fam = cases.family(row)
            if fam not in seen:
                small.append(row)
                seen.add(fam)
        write_rows(output(cfg, 'manifests', role+'.jsonl'), small)
        selected.extend(small)
    checkpoint = train.train(cfg)
    assert checkpoint.is_file()
    intervene.run(cfg)
    lattice.run(cfg)
    replacement.run(cfg)
    lso_forwards.run(cfg)
    lso_forwards.run(cfg, clean=True)
    checkpoint_eval.run(cfg)
    checkpoint_eval.run(cfg, noise_sweep=True)
    timing = latency.run(cfg)
    return cfg, selected, timing


def test_pipeline_and_signs(pipeline):
    cfg, rows, timing = pipeline
    result = list(read_rows(output(cfg, 'per_case', 'lso_21_original.jsonl')))
    assert len(result) == 15
    assert {r['family'] for r in result} == {'misregistration', 'subject_swap', 'noise', 'motion', 'bias', 'regional_dropout'}
    for r in result:
        assert not r['target_access_for_estimator']
        for s in r['sources']:
            for m in ('ssim_brain', 'psnr_brain', 'ssim_whole'):
                u = r['utility'][s][m]
                assert u == r['drop'][s][m]-r['keep'][m]
                assert abs(u-(r['H'][s][m]-r['V'][s][m])) < 1e-12
                assert r['lso'][s][m] == np.median([v[m] for v in r['pseudo_effects'][s].values()])
    clean = list(read_rows(output(cfg, 'per_case', 'clean_lso_21_original.jsonl')))
    assert clean and all(r['family'] == 'clean' for r in clean)
    replaced = list(read_rows(output(cfg, 'per_case', 'replacement_21_original.jsonl')))
    assert len(replaced) == 6 and all(len(r['interventions']) == 3 for r in replaced)
    lat = read_json(timing)
    assert {r['policy']: r['forwards'] for r in lat['samples']} == {'keep_all': 1, 'relational': 3, 'LSO': 9}
    cells = summarize.aggregate(output(cfg, 'per_case', 'families_21_original.jsonl'), **cfg['bootstrap'])
    assert set(cells) == {'status', 'utc', 'raw_sha256', 'raw', 'bootstrap', 'cells', 'primary_cells'}
    assert len(cells['primary_cells']) == 15
    write_json(output(cfg, 'summaries', 'families.json'), cells)
    lat_summary = summarize.aggregate_latency(timing, **cfg['bootstrap'])
    assert set(lat_summary) == {'status', 'utc', 'raw_sha256', 'gpu', 'torch', 'cuda', 'groups', 'paired'}
    write_json(output(cfg, 'summaries', 'latency.json'), lat_summary)


def test_lattice_and_source_only_estimator(pipeline):
    cfg, rows, _ = pipeline
    raw = list(read_rows(output(cfg, 'per_case', 'lattice_21_original.jsonl')))
    for r in raw:
        assert len(r['lattice']) == len(r['zero_lattice']) == 7
        assert len(r['zero_fill']) == 3
        assert sum(r['shapley'].values()) == pytest.approx(
            r['lattice']['+'.join(r['sources'])]['ssim_brain']-r['empty_all_zero_reference']['ssim_brain'])
    loader = cases.CaseLoader(cfg)
    allclean, _, src = loader.load(rows[0])
    calls = []
    def predict(inputs, target):
        assert target not in inputs and inputs
        calls.append((tuple(inputs), target))
        return np.mean(list(inputs.values()), axis=0)*.9+.01
    score = lso_forwards.pseudo_scores(predict, src)
    assert len(calls) == 9
    assert all(t in src and set(s).issubset(src) for s, t in calls)
    assert all(np.isfinite(v['ssim_brain']) for v in score['lso'].values())
    with pytest.raises(ValueError, match='undefined'):
        lso_forwards.pseudo_scores(predict, dict(list(src.items())[:2]))
    mask = brain_mask(allclean)
    assert not mask[0, 0] and allclean['t2w'][0, 0] > 0
    a = allclean['t1n']
    assert metric_bundle(a, a, mask)['ssim_brain'] == 1.


def test_exact_resume_and_validation_selection(pipeline):
    cfg, _, _ = pipeline
    first = output(cfg, 'checkpoints/seed_21/step_2.pth')
    extended = copy.deepcopy(cfg)
    extended['train']['continuation'] = True
    final = train.train(extended, str(first))
    payload = torch.load(final, weights_only=False)
    assert payload['step'] >= 4
    assert output(cfg, 'checkpoints/seed_21/step_4.pth').exists()
    validation = read_json(output(cfg, 'checkpoints/seed_21/validation.json'))
    assert set(validation) == {'history', 'best_step', 'best', 'secondary_stop'}
    assert validation['best'] == max(x['validation']['patient_macro_ssim'] for x in validation['history'])
    reference = copy.deepcopy(cfg)
    reference['out'] = str(Path(cfg['out']).with_name('uninterrupted'))
    reference['train'].update(max_steps=4, validate=False)
    # Reuse only the fixed data manifests; training remains an independent run.
    write_rows(output(reference, 'manifests/train_fit.jsonl'), read_rows(output(cfg, 'manifests/train_fit.jsonl')))
    train.train(reference)
    a = torch.load(output(cfg, 'checkpoints/seed_21/step_4.pth'), weights_only=False)['model']
    b = torch.load(output(reference, 'checkpoints/seed_21/last.pth'), weights_only=False)['model']
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_published_checkpoint_layout():
    cfg = yaml.safe_load((HERE/'configs/paper.yaml').read_text())
    layout = read_json(HERE/'tests/checkpoint_layout.json')
    state = build_model(cfg).state_dict()
    assert {k: list(v.shape) for k, v in state.items()} == layout


def test_frozen_cohort_and_module_cli(pipeline):
    cfg, _, _ = pipeline
    groups = read_json(HERE/'configs/patients.json')
    cohort = data.select_cohort(groups)
    assert len(cohort['subjects']) == 224 and len(cohort['original']) == 24
    assert sum('-MEN-' in s for s in cohort['subjects']) == 112
    assert set(cohort['subjects']) == set(read_json(HERE/'configs/slice_roles.json'))
    config_path = Path(cfg['out']).parent/'smoke.yaml'
    result = subprocess.run([sys.executable, '-m', 'experiments.mria.summarize', '--config', str(config_path),
                             '--kind', 'families', '--device', 'cpu'], cwd=HERE.parents[1],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert output(cfg, 'summaries/families_21_original.json').is_file()


def test_nifti_import(tmp_path):
    nib = pytest.importorskip('nibabel')
    cfg = yaml.safe_load((HERE/'configs/paper.yaml').read_text())
    subject = 'BraTS-MEN-00001-000'
    patients = tmp_path/'patients.json'
    patients.write_text(json.dumps({'train_fit': [subject]}))
    cfg['data'].update(raw_root=str(tmp_path/'raw'), root=str(tmp_path/'slices'), patients=str(patients))
    folder = tmp_path/'raw'/subject
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    array = rng.uniform(0, 1000, (240, 240, 155)).astype(np.float32)
    for m in ('t1n', 't1c', 't2w', 't2f', 'seg'):
        data = (array > 900).astype(np.uint8) if m == 'seg' else array
        nib.save(nib.Nifti1Image(data, np.eye(4)), folder/f'{subject}-{m}.nii.gz')
    assert prepare.prepare(cfg, workers=1) == 1
    assert len(list((tmp_path/'slices').rglob('*.npy'))) == 5*80
    t1c = np.load(tmp_path/'slices/t1c/train'/f'{subject}_t1c_slice_050.npy')
    assert t1c.shape == (256, 256) and t1c.dtype == np.float32 and 0 <= t1c.min() and t1c.max() == 1
    assert np.load(tmp_path/'slices/seg/train'/f'{subject}_seg_slice_116.npy').dtype == np.uint8
