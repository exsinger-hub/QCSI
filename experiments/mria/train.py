"""Clean J0 training and fixed/validation-selected continuation.

Validation JSON matches results/checkpoints_mixtures/A2_mria_21_validation.json:
history[{step, validation, utc}], best_step, best, secondary_stop.
"""
from __future__ import annotations

from datetime import datetime, timezone
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from .cases import CaseLoader
from .common import configure, output, parser, write_json
from .data import JointTargetDataset, collate
from .losses import _to_device, training_step
from .metrics import brain_mask, checkpoint_metrics
from .model import build_model
from .randomness import fix_seeds, seed_restore, seed_snapshot, worker_init_fn


def validate(model, dataset, cfg, device, generator):
    rng, loader_rng = seed_snapshot(), generator.get_state()
    loader = CaseLoader(cfg)
    values = {}
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(dataset), 8):
            batch = collate([dataset[j] for j in range(start, min(start+8, len(dataset)))])
            moved = _to_device(batch, device)
            predictions = model(moved['inputs'], moved['input_ids'], moved['target_ids'], moved['case_id'])['predictions']
            for j, pred in enumerate(predictions):
                subject = batch['subject_id'][j]
                mask = brain_mask(loader.arrays(subject, batch['slice_k'][j]))
                scores = [checkpoint_metrics(p, y, mask)['ssim_brain']
                          for p, y in zip(pred.cpu().numpy(), batch['targets'][j].numpy())]
                values.setdefault(subject, []).append(float(np.mean(scores)))
    model.train()
    seed_restore(rng)
    generator.set_state(loader_rng)
    if not values:
        raise ValueError('No validation patients remain after excluding training and evaluation patients.')
    return dict(patient_macro_ssim=float(np.mean([np.mean(v) for v in values.values()])),
                patients={p: float(np.mean(v)) for p, v in values.items()},
                n_patients=len(values), n_rows=sum(map(len, values.values())))


def train(cfg, resume=None):
    seed = int(cfg['seed'])
    fix_seeds(seed)
    torch.set_num_threads(cfg.get('threads', 4))
    device = torch.device(cfg['device'])
    tc = cfg['train']
    dataset = JointTargetDataset(cfg, output(cfg, 'manifests', 'train_fit.jsonl'))
    generator = torch.Generator().manual_seed(seed)
    workers = tc['num_workers']
    loader = DataLoader(dataset, batch_size=tc['batch_size'], shuffle=True, generator=generator,
                        num_workers=workers, collate_fn=collate, worker_init_fn=worker_init_fn,
                        persistent_workers=workers > 0, pin_memory=device.type == 'cuda', drop_last=True)
    if not len(loader):
        raise ValueError('Training manifest must contain at least one full batch.')
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tc['lr']))
    run = output(cfg, 'checkpoints', f'seed_{seed}')
    run.mkdir(parents=True, exist_ok=True)
    (run/'config_resolved.yaml').write_text(yaml.safe_dump(cfg, sort_keys=True), encoding='utf-8')
    continuation = tc.get('continuation', False)
    valset = JointTargetDataset(cfg, output(cfg, 'manifests', 'validation.jsonl')) if (continuation or tc.get('validate', True)) else None
    step, epoch, batch_in_epoch = 0, 0, 0
    history, best_step, stale, secondary_stop = [], 0, 0, None
    anchor = best = -float('inf')
    iterator = None
    if resume:
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        required = {'optimizer', 'rng', 'loader_generator', 'loader_epoch', 'batch_in_epoch'}
        if not required.issubset(ck):
            raise ValueError('This weight-only checkpoint cannot continue the exact optimizer/RNG stream. '
                             'Replay J0 training to create a complete training checkpoint.')
        model.load_state_dict(ck['model'], strict=True)
        optimizer.load_state_dict(ck['optimizer'])
        step, epoch, batch_in_epoch = ck['step'], ck['loader_epoch'], ck['batch_in_epoch']
        # Replay only data iteration to recover sampler and persistent-worker state.
        for e in range(epoch+1):
            iterator = iter(loader)
            for _ in range(batch_in_epoch if e == epoch else len(loader)):
                next(iterator)
            if e < epoch:
                try:
                    next(iterator)
                except StopIteration:
                    pass
        if not torch.equal(generator.get_state(), ck['loader_generator']):
            raise RuntimeError('Loader random state differs; keep batch size and worker count unchanged.')
        seed_restore(ck['rng'])
        history = ck.get('history', [])
        best, best_step = ck.get('best', best), ck.get('best_step', best_step)
        anchor, stale = ck.get('anchor', anchor), ck.get('stale', stale)
        secondary_stop = ck.get('secondary_stop')

    def save(name):
        torch.save(dict(model=model.state_dict(), config=cfg, seed=seed, step=step,
                        joint_target=True, exchange_mode='none', fusion_mode='hemis',
                        target_protocol='variable-unordered-set-v1', optimizer=optimizer.state_dict(),
                        rng=seed_snapshot(), loader_generator=generator.get_state(),
                        loader_epoch=epoch, batch_in_epoch=batch_in_epoch,
                        history=history, best=best, best_step=best_step,
                        anchor=anchor, stale=stale, secondary_stop=secondary_stop), run/name)

    def validation():
        nonlocal best, best_step, anchor, stale, secondary_stop
        val = validate(model, valset, cfg, device, generator)
        score = val['patient_macro_ssim']
        history.append(dict(step=step, validation=val, utc=datetime.now(timezone.utc).isoformat()))
        if secondary_stop is None:
            if score >= anchor + tc['min_improvement']:
                anchor, stale = score, 0
            else:
                stale += 1
            if score > best:
                best, best_step = score, step
                save('secondary_best.pth')
            if (step >= tc['minimum_selection_step'] and stale >= tc['patience']) or step == tc['selection_max_steps']:
                secondary_stop = step
        write_json(run/'validation.json', dict(history=history, best_step=best_step,
                                               best=best, secondary_stop=secondary_stop))

    # Historical continuation validates the 3k boundary again after restoring it.
    if continuation and resume and step == tc.get('original_steps', 3000):
        validation()
    start = time.monotonic()
    model.train()
    # Do not reseed here: original J0 training consumes model-initialization draws.
    limit = tc['selection_max_steps'] if continuation else tc['max_steps']
    while step < limit:
        if iterator is None:
            iterator, batch_in_epoch = iter(loader), 0
        try:
            batch = next(iterator)
        except StopIteration:
            epoch += 1
            iterator = None
            continue
        loss, parts = training_step(model, batch, optimizer, device,
                                    w_l1=cfg['loss']['l1'], w_ssim=cfg['loss']['ssim'])
        step += 1
        batch_in_epoch += 1
        if step == 1 or step % tc['log_every'] == 0:
            print(f'step={step} loss={loss:.6f} elapsed_seconds={time.monotonic()-start:.1f}', flush=True)
        if step == tc.get('original_steps', 3000):
            save(f'step_{step}.pth')
            if not continuation and step == limit:
                break
        if valset is not None and step % tc['validate_every'] == 0:
            validation()
            save('latest.pth')
        if continuation and step == tc['fixed_steps']:
            save(f'step_{step}.pth')
        if continuation and step >= tc['fixed_steps'] and secondary_stop is not None:
            break
    save('last.pth')
    return run/'last.pth'


def main():
    p = parser(__doc__)
    p.add_argument('--resume')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--num-workers', type=int)
    p.add_argument('--continue-training', action='store_true')
    args = p.parse_args()
    cfg = configure(args)
    for name in ('max_steps', 'batch_size', 'num_workers'):
        if getattr(args, name) is not None:
            cfg['train'][name] = getattr(args, name)
    if args.continue_training:
        cfg['train']['continuation'] = True
    print(train(cfg, args.resume))


if __name__ == '__main__':
    main()
