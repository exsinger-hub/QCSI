"""Batch-one FP32 latency, matching the checkpoint experiment's timing boundaries.

summarize.py produces the numerical schema of
results/checkpoints_mixtures/mria/A1_mria_21_original_latency.json.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .cases import CaseLoader, family, iter_cases
from .common import checkpoint_path, configure, output, parser, write_json
from .evidence import set_relative_scores
from .metrics import checkpoint_metrics
from .model import Predictor


def time_case(adapter, src, target, patient, case_id, warmup=5, repetitions=10):
    names, k = list(src), len(src)
    tasks = {'keep_all': [(src, target)], 'relational': [({i: src[i]}, target) for i in names]}
    if k >= 3:
        tasks['LSO'] = []
        for j in names:
            rest = [i for i in names if i != j]
            tasks['LSO'].append(({i: src[i] for i in rest}, j))
            for i in rest:
                tasks['LSO'].append(({h: src[h] for h in rest if h != i}, j))
    cuda = adapter.device.type == 'cuda'
    sync = lambda: torch.cuda.synchronize(adapter.device) if cuda else None
    results = []
    with torch.inference_mode():
        for label, jobs in tasks.items():
            tensors = [adapter.prepare(s, t) for s, t in jobs]
            for _ in range(warmup):
                for x in tensors:
                    adapter.forward(x)
            sync()
            for repetition in range(repetitions):
                wall = time.perf_counter()
                tensors = [adapter.prepare(s, t) for s, t in jobs]
                sync()
                preparation_ms = (time.perf_counter()-wall)*1000
                wall = time.perf_counter()
                if cuda:
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(torch.cuda.current_stream(adapter.device))
                predictions = [adapter.forward(x) for x in tensors]
                if cuda:
                    b.record(torch.cuda.current_stream(adapter.device))
                sync()
                device_ms = a.elapsed_time(b) if cuda else (time.perf_counter()-wall)*1000
                forward_ms = (time.perf_counter()-wall)*1000
                wall = time.perf_counter()
                images = [p.float().cpu().numpy() for p in predictions]
                transfer_ms = (time.perf_counter()-wall)*1000
                wall = time.perf_counter()
                if label == 'LSO':
                    for im, (_, pseudo) in zip(images, jobs):
                        checkpoint_metrics(im, src[pseudo], src[pseudo] > 0)
                elif label == 'relational':
                    set_relative_scores(np.stack(images))
                metric_ms = (time.perf_counter()-wall)*1000
                wall = time.perf_counter()
                # The reference times a deletion action for every label, including keep_all.
                adapter({i: src[i] for i in names[1:]}, target)
                sync()
                action_ms = (time.perf_counter()-wall)*1000
                results.append(dict(patient=patient, case_id=case_id, k=k, policy=label, repetition=repetition,
                    forwards=len(jobs), input_preparation_wall_ms=preparation_ms, device_forward_ms=device_ms,
                    forward_wall_ms=forward_ms, output_transfer_ms=transfer_ms, metric_wall_ms=metric_ms,
                    action_forward_wall_ms=action_ms,
                    scoring_plus_action_wall_ms=preparation_ms+forward_ms+transfer_ms+metric_ms+action_ms,
                    batch_size=1, precision='FP32', warmup_repetitions=warmup))
    return results


def run(cfg):
    adapter = Predictor(checkpoint_path(cfg), cfg['device'], cfg.get('threads', 4))
    loader = CaseLoader(cfg)
    rows = [r for r in iter_cases(cfg, k=3) if family(r) == 'noise']
    patients = sorted({r['subject_id'] for r in rows})[:cfg['latency']['patients']]
    seen, samples = set(), []
    for row in rows:
        p = row['subject_id']
        if p not in patients or p in seen:
            continue
        _, _, src = loader.load(row, 1.)
        samples.extend(time_case(adapter, src, row['target_modality'], p, row['case_id'],
                                  cfg['latency']['warmup'], cfg['latency']['repetitions']))
        seen.add(p)
    if not samples:
        raise ValueError('Latency requires at least one noise case.')
    result = dict(samples=samples, gpu={'name': torch.cuda.get_device_name(adapter.device)} if adapter.device.type == 'cuda' else None,
                  device=str(adapter.device), torch=torch.__version__, cuda=torch.version.cuda,
                  latency_patients=patients,
                  scope='Input preparation, device forwards, output transfer, CPU metrics and one deletion action timed separately.')
    path = output(cfg, 'per_case', f"latency_{cfg['seed']}_{cfg.get('endpoint', 'original')}.json")
    write_json(path, result)
    return path


if __name__ == '__main__':
    print(run(configure(parser(__doc__).parse_args())))
