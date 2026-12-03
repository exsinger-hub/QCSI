"""Run native SAR interventions and write per-patch ``eval_*.npz`` files.

For a two-source model the complete nonempty lattice is ``keep`` (SAR+optical),
``sar`` (optical deletion), and ``opt`` (SAR deletion).  The resulting arrays
are the per-case inputs summarized in
``results/sar/unet/sar_results.json`` and ``results/sar/transformer/sar_results.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import (METRICS, Patches, SUBSETS, autocast_context, device_from_config, load_config,
                   read_splits, roi_cloud, roi_eval_list)
from .models import build_model


def selected_step(run: Path, cfg: dict, explicit: int | None) -> int:
    if explicit is not None:
        return explicit
    configured = cfg.get("selected_step", cfg.get("analysis", {}).get("selected_step"))
    if configured is not None:
        return int(configured)
    history = run / "history.json"
    if history.exists():
        records = json.loads(history.read_text())
        candidates = [r for r in records if "val_ssim" in r and "keep" in r["val_ssim"]]
        if candidates:
            return int(max(candidates, key=lambda r: (r["val_ssim"]["keep"], -r["step"]))["step"])
        if records:
            return int(records[-1]["step"])
    checkpoints = sorted(run.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint found under {run}")
    return int(checkpoints[-1].stem.split("_")[-1])


def load_model(cfg: dict, run: Path, step: int, device: torch.device) -> torch.nn.Module:
    model = build_model(cfg).to(device)
    checkpoint_path = run / f"ckpt_{step}.pt"
    if not checkpoint_path.exists() and step == -1:
        checkpoint_path = run / "final.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # torch 2.0/2.1 compatibility
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    return model.eval()


def _run_dir(cfg: dict, split: str, explicit: str | None) -> Path:
    return Path(explicit) if explicit else Path(cfg["out"]) / split


@torch.no_grad()
def evaluate_native(cfg: dict, split: str, which: str = "test", step: int | None = None,
                    run: str | None = None, limit: int | None = None) -> Path:
    splits = read_splits(cfg["split_file"])
    rois = roi_eval_list(split, which, splits)
    run_dir = _run_dir(cfg, split, run)
    actual_step = selected_step(run_dir, cfg, step)
    device = device_from_config(cfg)
    model = load_model(cfg, run_dir, actual_step, device)
    ds = Patches(cfg["processed_root"], rois, augment=False, limit=limit, seed=0)
    workers = int(cfg.get("eval_workers", cfg.get("workers", 6)))
    loader = DataLoader(ds, batch_size=int(cfg.get("eval_batch_size", 24)), num_workers=workers,
                        pin_memory=device.type == "cuda")
    rows: dict[str, list[torch.Tensor]] = {f"{name}_{metric}": []
                                            for name in SUBSETS for metric in METRICS}
    rows["rel_dis"], rows["idx"] = [], []
    amp = bool(cfg.get("amp", True))
    for sar, optical, target, indices in loader:
        sar, optical, target = sar.to(device), optical.to(device), target.to(device)
        predictions: dict[str, torch.Tensor] = {}
        for name, mask_value in SUBSETS.items():
            mask = torch.tensor(mask_value, dtype=torch.float32, device=device).expand(len(sar), 2)
            with autocast_context(device, amp):
                predictions[name] = model(sar, optical, mask).float().clamp(0, 1)
            from .data import metrics, ssim_map
            for metric, value in metrics(predictions[name], target).items():
                rows[f"{name}_{metric}"].append(value.cpu())
        rows["rel_dis"].append((1 - ssim_map(predictions["sar"], predictions["opt"]).mean((1, 2, 3))).cpu())
        rows["idx"].append(indices)
    arrays = {key: torch.cat(value).numpy() for key, value in rows.items()}
    indices = arrays.pop("idx").astype(np.int64)
    roi_of = np.asarray([ds.index[int(index)][0] for index in indices])
    patch_of = np.asarray([ds.index[int(index)][1] for index in indices], dtype=np.int64)
    cloud = np.stack([roi_cloud(cfg["processed_root"], roi, int(patch))
                      for roi, patch in zip(roi_of, patch_of)])
    tag = f"official_{which}_step{actual_step}" if split == "official" else f"{split}_step{actual_step}"
    output = run_dir / f"eval_{tag}.npz"
    np.savez(output, roi=roi_of, patch=patch_of, cloud_score=cloud[:, 0],
             cloud_frac=cloud[:, 1], change_frac=cloud[:, 2], **arrays)
    summary = {key: float(value.mean()) for key, value in arrays.items()}
    (run_dir / f"eval_{tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{tag}: {len(indices)} patches", json.dumps({k: round(v, 4) for k, v in summary.items() if k.endswith("ssim")}))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--which", default="test", choices=("train", "validation", "test"))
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
    evaluate_native(cfg, args.split, args.which, args.step, args.run, args.limit)


if __name__ == "__main__":
    main()

