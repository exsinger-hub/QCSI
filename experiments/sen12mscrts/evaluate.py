"""Per-case arrays for all 15 native subsets and three optical zero-fill controls.

These feed results/sen12mscrts/results/N1_results.json and
results/sen12mscrts/patch_fidelity.json through the analyze entry point.
"""

import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import autocast, dump, mask_for, metrics13, ssim_map
from .config import load, parser, path
from .data import Patches
from .model import SetFuseUNet

METRICS = ["ssim", "psnr", "sam", "mae", "rmse"]


@torch.no_grad()
def evaluate(cfg, split):
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(cfg["threads"])
    # Evaluation keeps the original PyTorch backend defaults (training enables TF32).
    opts = cfg["evaluate"]
    checkpoint = path(cfg, "checkpoint")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = SetFuseUNet(**state.get("model_config", cfg["model"])).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    ds = Patches(cfg, split)
    dl = DataLoader(
        ds,
        batch_size=opts["batch_size"],
        num_workers=opts["workers"],
        pin_memory=device.type == "cuda",
    )
    rows = {k: [] for k in METRICS}
    rows.update({f"zero_{k}": [] for k in METRICS})
    rows.update(relation=[], empty_ssim=[], index=[])
    started = time.time()
    for batch, (sar, opt, target, idx) in enumerate(dl):
        sar, opt, target = (x.to(device, non_blocking=True) for x in (sar, opt, target))
        batch_metrics = {k: [] for k in METRICS}
        singles = {}
        for code in range(1, 16):
            with autocast(device, opts["precision"]):
                pred = model(sar, opt, mask_for(code, len(sar), device)).float().clamp(0, 1)
            if code in (1, 2, 4, 8):
                singles[code] = pred
            mm = metrics13(pred, target)
            for key in METRICS:
                batch_metrics[key].append(mm[key].cpu().numpy())
        for key in METRICS:
            rows[key].append(np.stack(batch_metrics[key], 1))
        distance = torch.zeros((len(sar), 4, 4), device=device)
        for i, j in itertools.combinations(range(4), 2):
            value = 1 - ssim_map(singles[1 << i], singles[1 << j]).mean((1, 2, 3))
            distance[:, i, j] = distance[:, j, i] = value
        relation = torch.stack(
            [distance[:, i, [j for j in range(4) if i != j]].median(1).values for i in range(4)], 1
        )
        rows["relation"].append(relation.cpu().numpy())
        # The empty anchor is a zero image, never an executable empty subset.
        rows["empty_ssim"].append(
            ssim_map(torch.zeros_like(target), target).mean((1, 2, 3)).cpu().numpy()
        )
        zeros = {k: [] for k in METRICS}
        for date in range(3):
            z = opt.clone()
            z[:, date] = 0
            with autocast(device, opts["precision"]):
                pred = model(sar, z, mask_for(15, len(sar), device)).float().clamp(0, 1)
            mm = metrics13(pred, target)
            for key in METRICS:
                zeros[key].append(mm[key].cpu().numpy())
        for key in METRICS:
            rows["zero_" + key].append(np.stack(zeros[key], 1))
        rows["index"].append(idx.numpy())
        if batch % 20 == 0:
            print(
                json.dumps(
                    {
                        "split": split,
                        "cases": min((batch + 1) * opts["batch_size"], len(ds)),
                        "total": len(ds),
                        "elapsed_s": time.time() - started,
                    }
                ),
                flush=True,
            )
    arrays = {k: np.concatenate(v) for k, v in rows.items()}
    records = [ds.index[int(i)] for i in arrays.pop("index")]
    for key in (
        "roi",
        "patch",
        "cloud_fraction",
        "cloud_score",
        "input_dates",
        "target_date",
        "sar_date",
        "input_indices",
        "target_index",
    ):
        arrays[key] = np.array([r[key] for r in records])
    for key, values in arrays.items():
        if values.dtype.kind in "fiu" and not np.isfinite(values).all():
            raise ValueError(f"Nonfinite evaluation array: {key}")
    output = Path(cfg["out"])
    output.mkdir(parents=True, exist_ok=True)
    filename = output / f"eval_{split}.npz"
    temporary = filename.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(filename)
    dump(
        output / f"eval_{split}.json",
        {
            "status": "complete",
            "purpose": "endpoint_evaluation",
            "split": split,
            "n_patches": len(records),
            "n_roi": len(set(arrays["roi"])),
            "checkpoint_step": state["step"],
            "native_subset_codes": list(range(1, 16)),
            "zero_filled_optical_indices": [0, 1, 2],
            "elapsed_s": time.time() - started,
        },
    )
    return arrays


def main(argv=None):
    ap = parser(__doc__)
    ap.add_argument("--split", required=True, choices=("val", "test"))
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--workers", type=int)
    args = ap.parse_args(argv)
    cfg = load(args)
    if args.checkpoint:
        cfg["paths"]["checkpoint"] = str(args.checkpoint)
    if args.workers is not None:
        cfg["evaluate"]["workers"] = args.workers
    evaluate(cfg, args.split)


if __name__ == "__main__":
    main()
