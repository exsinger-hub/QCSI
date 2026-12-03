"""Train with effective batch 16; select maximum validation ROI-macro SSIM."""

import contextlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .common import autocast, dump, mask_for, sample_masks, ssim_map
from .config import load, parser
from .data import BlockStream, Patches
from .model import SetFuseUNet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loss_fn(pred, target, ssim_weight=0.5):
    pred = pred.float()
    return F.l1_loss(pred, target) + ssim_weight * (1 - ssim_map(pred, target).mean())


@torch.no_grad()
def validate(model, loader, device, precision):
    model.eval()
    by_roi = {}
    for sar, opt, target, indices in loader:
        sar, opt, target = (x.to(device, non_blocking=True) for x in (sar, opt, target))
        with autocast(device, precision):
            pred = model(sar, opt, mask_for(15, len(sar), device))
        vals = ssim_map(pred.float().clamp(0, 1), target).mean((1, 2, 3)).cpu().tolist()
        for i, value in zip(indices.tolist(), vals):
            roi = loader.dataset.index[i]["roi"]
            by_roi.setdefault(roi, []).append(value)
    model.train()
    means = {roi: float(np.mean(values)) for roi, values in by_roi.items()}
    return {
        "roi_macro_ssim": float(np.mean(list(means.values()))),
        "roi_ssim": means,
        "n_roi": len(means),
        "n_patches": sum(map(len, by_roi.values())),
    }


@torch.no_grad()
def fixed_loss(model, fixed, device, cfg):
    model.eval()
    sar, opt, target = (x.to(device) for x in fixed)
    value = 0.0
    batch = cfg["inference_batch"]
    for start in range(0, len(sar), batch):
        end = min(start + batch, len(sar))
        with autocast(device, cfg["precision"]):
            pred = model(sar[start:end], opt[start:end], mask_for(15, end - start, device))
        value += (
            float(loss_fn(pred, target[start:end], cfg["ssim_weight"])) * (end - start) / len(sar)
        )
    model.train()
    return value


def save_checkpoint(filename, state):
    temporary = filename.with_suffix(".tmp.pt")
    torch.save(state, temporary)
    temporary.replace(filename)


def fit(cfg):
    opts = cfg["train"]
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        device = torch.device("cuda", local_rank) if world > 1 else device
        torch.cuda.set_device(device)
    accumulation, remainder = divmod(opts["global_batch"], world * opts["microbatch"])
    if remainder or accumulation < 1:
        raise ValueError("global_batch must be divisible by world_size * microbatch")
    if world > 1:
        os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        return _fit(cfg, opts, device, rank, world, accumulation)
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def _fit(cfg, opts, device, rank, world, accumulation):
    seed_everything(cfg["seed"] + rank)
    torch.set_num_threads(cfg["threads"])
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    run = Path(cfg["out"])
    run.mkdir(parents=True, exist_ok=True)
    if (run / "latest.pt").exists() or (run / "best.pt").exists():
        raise FileExistsError("A checkpoint already exists; choose a new --out directory")
    steps = opts["steps"]
    if steps < 1:
        raise ValueError("train.steps must be positive")
    train = BlockStream(cfg, rank=rank, world=world)
    workers = opts["workers"]
    if len(train.blocks) < world * max(workers, 1):
        raise ValueError("Too many workers for the number of training blocks")
    loader_options = {"persistent_workers": True, "prefetch_factor": 2} if workers else {}
    dl = DataLoader(
        train,
        batch_size=opts["microbatch"],
        num_workers=workers,
        pin_memory=device.type == "cuda",
        **loader_options,
    )
    # Creating this iterator before model initialization preserves the RNG order.
    iterator = iter(dl)
    val_ds = Patches(cfg, "val", cap=opts["validation_cap"])
    val = DataLoader(
        val_ds,
        batch_size=opts["inference_batch"],
        num_workers=opts["validation_workers"],
        pin_memory=device.type == "cuda",
    )
    model = SetFuseUNet(**cfg["model"]).to(device)
    if world > 1:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    bare_model = model.module if world > 1 else model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opts["learning_rate"],
        betas=tuple(opts["betas"]),
        weight_decay=opts["weight_decay"],
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / opts["warmup_steps"])
        * 0.5
        * (1 + math.cos(math.pi * min(s, steps) / steps)),
    )
    fixed = next(iter(DataLoader(Patches(cfg, "train", cap=4), batch_size=4)))[:3]
    initial = fixed_loss(bare_model, fixed, device, opts)
    if not math.isfinite(initial):
        raise RuntimeError("Nonfinite initial fixed loss")
    history, losses = [], []
    histogram = torch.zeros(16, dtype=torch.int64, device=device)
    best = -float("inf")
    started = time.time()
    if rank == 0:
        dump(
            run / "config.json",
            {
                **cfg,
                "world_size": world,
                "accumulation": accumulation,
                "parameters": sum(p.numel() for p in model.parameters()),
            },
        )
        dump(
            run / "validation_manifest.json",
            [{"roi": r["roi"], "patch": r["patch"]} for r in val_ds.index],
        )
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        value = torch.zeros((), device=device)
        for micro in range(accumulation):
            sar, optical, target, _ = next(iterator)
            sar, optical, target = (x.to(device, non_blocking=True) for x in (sar, optical, target))
            mask, codes = sample_masks(len(sar), device)
            histogram += torch.bincount(codes, minlength=16)
            synchronization = (
                model.no_sync()
                if world > 1 and micro < accumulation - 1
                else contextlib.nullcontext()
            )
            with synchronization:
                with autocast(device, opts["precision"]):
                    pred = model(sar, optical, mask)
                loss = loss_fn(pred, target, opts["ssim_weight"])
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite loss")
                (loss / accumulation).backward()
            value += loss.detach() / accumulation
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), opts["gradient_clip"])
        if not bool(torch.isfinite(norm)):
            raise RuntimeError("Nonfinite gradients")
        optimizer.step()
        schedule.step()
        if world > 1:
            dist.all_reduce(value)
        losses.append(float(value / world))
        if rank == 0 and (step <= 10 or step % opts["log_every"] == 0):
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": losses[-1],
                        "mean_recent": float(np.mean(losses[-25:])),
                        "seconds_per_step": (time.time() - started) / step,
                    }
                ),
                flush=True,
            )
        if step % opts["validation_every"] == 0 or step == steps:
            if world > 1:
                dist.barrier()
            rng = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            }
            rngs = [None] * world if rank == 0 else None
            hist_total = histogram.clone()
            if world > 1:
                dist.gather_object(rng, rngs, dst=0)
                dist.all_reduce(hist_total)
            else:
                rngs = [rng]
            if rank == 0:
                validation = validate(bare_model, val, device, opts["precision"])
                improved = validation["roi_macro_ssim"] > best
                if improved:
                    best = validation["roi_macro_ssim"]
                history.append(
                    {
                        "step": step,
                        "train_loss": float(np.mean(losses[-50:])),
                        "validation": validation,
                        "elapsed_seconds": time.time() - started,
                    }
                )
                state = {
                    "model": bare_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": schedule.state_dict(),
                    "rng_states": rngs,
                    "step": step,
                    "best_val": best,
                    "history": history,
                    "subset_counts": hist_total.cpu().tolist(),
                    "model_config": cfg["model"],
                }
                save_checkpoint(run / "latest.pt", state)
                if improved:
                    save_checkpoint(run / "best.pt", state)
                dump(run / "history.json", history)
            if world > 1:
                dist.barrier()
    if rank == 0:
        result = {
            "steps": steps,
            "global_batch": opts["global_batch"],
            "initial_fixed_loss": initial,
            "final_fixed_loss": fixed_loss(bare_model, fixed, device, opts),
            "first50_loss": float(np.mean(losses[:50])),
            "last50_loss": float(np.mean(losses[-50:])),
            "subset_counts": hist_total.cpu().tolist(),
            "elapsed_seconds": time.time() - started,
        }
        dump(run / "training.json", result)
    if world > 1:
        dist.barrier()


def main(argv=None):
    ap = parser(__doc__)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--workers", type=int)
    args = ap.parse_args(argv)
    cfg = load(args)
    for key in ("steps", "workers"):
        if getattr(args, key) is not None:
            cfg["train"][key] = getattr(args, key)
    fit(cfg)


if __name__ == "__main__":
    main()
