"""Train one SAR generator from a YAML config.

The fresh-run defaults reproduce the paper protocol: random retained subsets
with probabilities 0.5/0.25/0.25, ``L1 + 0.5*(1-SSIM)``, AdamW, 1,000-step
warmup/cosine schedule, batch size eight, and 120,000 updates.  Checkpoints are
written as ``<out>/<split>/ckpt_<step>.pt`` with the original ``{"model",
"step"}`` payload, so old checkpoints remain loadable.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import (BlockStream, Patches, autocast_context, device_from_config, load_config,
                   metrics, read_splits, rois_for, sample_masks, seed_everything, ssim_map)
from .models import build_model

FIXED = {"mixed": None, "keep": (1.0, 1.0), "sar": (1.0, 0.0), "opt": (0.0, 1.0)}


def run_dir(cfg: dict, split: str, explicit: str | None = None) -> Path:
    root = Path(explicit) if explicit else Path(cfg["out"])
    return root if explicit else root / split


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, device: torch.device,
             amp: bool = True) -> dict[str, float]:
    model.eval()
    values: dict[str, list[torch.Tensor]] = {name: [] for name in ("keep", "sar", "opt")}
    for sar, optical, target, _ in loader:
        sar, optical, target = sar.to(device), optical.to(device), target.to(device)
        for name, mask_value in (("keep", (1, 1)), ("sar", (1, 0)), ("opt", (0, 1))):
            mask = torch.tensor(mask_value, dtype=torch.float32, device=device).expand(len(sar), 2)
            with autocast_context(device, amp):
                pred = model(sar, optical, mask)
            values[name].append(metrics(pred.float(), target)["ssim"].cpu())
    model.train()
    return {name: float(torch.cat(parts).mean()) for name, parts in values.items() if parts}


def train(cfg: dict, split: str, explicit_out: str | None = None, resume: str | None = None) -> Path:
    seed = int(cfg.get("seed", 0))
    seed_everything(seed)
    device = device_from_config(cfg)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = run_dir(cfg, split, explicit_out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_resolved.json").write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, indent=1))

    splits = read_splits(cfg["split_file"])
    train_rois, val_rois = rois_for(split, splits)
    if split != "official":
        val_rois = []  # Cross-fitting follows the fixed schedule and has no fold-specific selection.
    if cfg.get("available_only", False):
        processed = Path(cfg["processed_root"])
        train_rois = [roi for roi in train_rois if (processed / roi / "done").exists()]
        val_rois = [roi for roi in val_rois if (processed / roi / "done").exists()]
    if not train_rois:
        raise ValueError(f"no processed training ROIs found for split {split}")
    block = int(cfg.get("block", 32))
    stream = BlockStream(cfg["processed_root"], train_rois, block=block,
                         buffer=int(cfg.get("buffer", 256)), seed=seed)
    workers = int(cfg.get("workers", 6))
    batch_size = int(cfg.get("batch_size", 8))
    loader_kwargs = {"batch_size": batch_size, "num_workers": workers, "drop_last": True,
                     "pin_memory": device.type == "cuda"}
    if workers:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=int(cfg.get("prefetch_factor", 4)))
    train_loader = DataLoader(stream, **loader_kwargs)
    val_loader = None
    if val_rois:
        val_ds = Patches(cfg["processed_root"], val_rois, augment=False,
                         limit=int(cfg.get("validation_limit", 1024)), seed=0)
        val_loader = DataLoader(val_ds, batch_size=int(cfg.get("validation_batch_size", 32)),
                                num_workers=min(workers, 4), pin_memory=device.type == "cuda")

    model = build_model(cfg).to(device)
    print(f"train ROIs {len(train_rois)} patches {len(stream)}; validation ROIs {len(val_rois)}")
    print(f"architecture {cfg.get('architecture', 'unet')} parameters {sum(p.numel() for p in model.parameters())}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 2e-4)),
                                  weight_decay=float(cfg.get("weight_decay", 1e-4)), betas=(0.9, 0.99))
    iterations = int(cfg.get("iterations", 120000))
    warmup = int(cfg.get("warmup", 1000))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, step / max(warmup, 1)) *
        0.5 * (1 + math.cos(math.pi * min(step, iterations) / max(iterations, 1))))
    start = 0
    if resume:
        try:
            checkpoint = torch.load(resume, map_location=device, weights_only=False)
        except TypeError:  # torch 2.0/2.1 compatibility
            checkpoint = torch.load(resume, map_location=device)
        model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
        start = int(checkpoint.get("step", 0))
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        print(f"resumed at step {start}")

    amp = bool(cfg.get("amp", True))
    subset = str(cfg.get("subset", "mixed"))
    if subset not in FIXED:
        raise ValueError(f"unknown subset {subset}")
    history: list[dict] = []
    history_path = out / "history.json"
    if history_path.exists() and start:
        history = json.loads(history_path.read_text())
    step, t0, skipped = start, time.time(), 0
    iterator = iter(train_loader)
    eval_every = int(cfg.get("eval_every", 7500))
    while step < iterations:
        sar, optical, target, _ = next(iterator)
        sar, optical, target = sar.to(device, non_blocking=True), optical.to(device, non_blocking=True), target.to(device, non_blocking=True)
        mask = sample_masks(len(sar), device, FIXED[subset])
        try:
            with autocast_context(device, amp):
                pred = model(sar, optical, mask)
            pred = pred.float()
            loss = F.l1_loss(pred, target) + 0.5 * (1 - ssim_map(pred, target).mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            skipped += 1
            print(f"skipped CUDA OOM batch at step {step} (total {skipped})", flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1
        if step % 200 == 0 or step == iterations:
            print(f"step {step} loss {loss.item():.4f} {(time.time() - t0) / max(step - start, 1):.3f}s/it", flush=True)
        if step % eval_every == 0 or step == iterations:
            record: dict = {"step": step, "loss": float(loss.item())}
            if val_loader is not None:
                record["val_ssim"] = validate(model, val_loader, device, amp)
            history.append(record)
            torch.save({"model": model.state_dict(), "step": step,
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
                       out / f"ckpt_{step}.pt")
            history_path.write_text(json.dumps(history, indent=1))
            print(json.dumps(record), flush=True)
    torch.save({"model": model.state_dict(), "step": step,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, out / "final.pt")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--iterations", "--iters", type=int)
    parser.add_argument("--batch-size", "--bs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--eval-every", "--eval_every", type=int)
    parser.add_argument("--subset", choices=tuple(FIXED))
    parser.add_argument("--available-only", "--available_only", action="store_true",
                        help="use only processed ROIs (useful while preparing a partial fixture)")
    parser.add_argument("--data-root")
    parser.add_argument("--out")
    parser.add_argument("--device")
    parser.add_argument("--resume")
    args = parser.parse_args()
    overrides = {"data_root": args.data_root, "out": args.out, "device": args.device,
                 "seed": args.seed, "iterations": args.iterations, "batch_size": args.batch_size,
                 "workers": args.workers, "eval_every": args.eval_every, "subset": args.subset,
                 "available_only": True if args.available_only else None}
    cfg = load_config(args.config, overrides)
    train(cfg, args.split or str(cfg.get("split", "official")), resume=args.resume)


if __name__ == "__main__":
    main()

