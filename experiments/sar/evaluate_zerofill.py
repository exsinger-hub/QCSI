"""Evaluate native removal versus zero-filled-present source ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Patches, autocast_context, device_from_config, load_config, read_splits, roi_cloud
from .evaluate import load_model, selected_step

KEEP_METRICS = ("ssim", "psnr", "sam")


@torch.no_grad()
def evaluate_zero_fill(cfg: dict, fold: int, step: int | None = None, run: str | None = None,
                       limit: int | None = None) -> Path:
    splits = read_splits(cfg["split_file"])
    rois = list(splits["folds"][fold])
    run_dir = Path(run) if run else Path(cfg["out"]) / f"fold{fold}"
    actual_step = selected_step(run_dir, cfg, step)
    device = device_from_config(cfg)
    model = load_model(cfg, run_dir, actual_step, device)
    ds = Patches(cfg["processed_root"], rois, augment=False, limit=limit, seed=0)
    workers = int(cfg.get("eval_workers", cfg.get("workers", 6)))
    loader = DataLoader(ds, batch_size=int(cfg.get("eval_batch_size", 24)), num_workers=workers,
                        pin_memory=device.type == "cuda")
    arms = ("keep", "rm_opt", "zf_opt", "rm_sar", "zf_sar")
    rows: dict[str, list[torch.Tensor]] = {f"{arm}_{metric}": [] for arm in arms for metric in KEEP_METRICS}
    indices: list[torch.Tensor] = []
    amp = bool(cfg.get("amp", True))
    for sar, optical, target, batch_indices in loader:
        sar, optical, target = sar.to(device), optical.to(device), target.to(device)
        b = len(sar)
        both = torch.ones(b, 2, device=device)
        configs = {
            "keep": (sar, optical, both),
            "rm_opt": (sar, optical, torch.tensor([1.0, 0.0], device=device).expand(b, 2)),
            "zf_opt": (sar, torch.zeros_like(optical), both),
            "rm_sar": (sar, optical, torch.tensor([0.0, 1.0], device=device).expand(b, 2)),
            "zf_sar": (torch.zeros_like(sar), optical, both),
        }
        from .data import metrics
        for arm, (sar_in, opt_in, mask) in configs.items():
            with autocast_context(device, amp):
                pred = model(sar_in, opt_in, mask).float().clamp(0, 1)
            values = metrics(pred, target)
            for metric in KEEP_METRICS:
                rows[f"{arm}_{metric}"].append(values[metric].cpu())
        indices.append(batch_indices)
    flat_indices = torch.cat(indices).numpy().astype(np.int64)
    arrays = {key: torch.cat(value).numpy() for key, value in rows.items()}
    roi_of = np.asarray([ds.index[int(index)][0] for index in flat_indices])
    patch_of = np.asarray([ds.index[int(index)][1] for index in flat_indices], dtype=np.int64)
    output = run_dir / f"zerofill_fold{fold}_step{actual_step}.npz"
    np.savez(output, roi=roi_of, patch=patch_of, **arrays)
    print(f"fold {fold}: {len(flat_indices)} patches", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--run", "--run-dir")
    parser.add_argument("--batch-size", "--bs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--data-root")
    parser.add_argument("--out")
    parser.add_argument("--device")
    args = parser.parse_args()
    cfg = load_config(args.config, {"data_root": args.data_root, "out": args.out,
                                    "device": args.device, "eval_batch_size": args.batch_size,
                                    "eval_workers": args.workers})
    evaluate_zero_fill(cfg, args.fold, args.step, args.run, args.limit)


if __name__ == "__main__":
    main()

