"""Matched noise/SNR grid for results/checkpoints_mixtures/IXI_*_cells.json."""

import time
from pathlib import Path

import numpy as np
import torch

from .common import (
    append,
    corrupt,
    load_subject,
    metrics,
    sample_indices,
    save,
    stable_seed,
    subject_groups,
)
from .config import output_path, parse_config
from .model import load_model, predict
from .snr import match_snr, snr
from .timing import time_case


def make_cells(cfg, row, images, masks):
    """Keep the original slice/target/source order and float16 SNR reference."""
    for j in sample_indices(len(images), cfg["evaluation"]["slices"]):
        for target in cfg["evaluation"]["targets"]:
            source = [i for i in range(3) if i != target]
            for position, role in enumerate(source):
                seed = stable_seed(cfg["seed"], row["subject"], j, target, position, "noise")
                a, mask = images[j, role], masks[j].astype(bool)
                base = {
                    "patient": row["subject"],
                    "case_id": f"{row['subject']}|{j}|{target}|{position}",
                    "slice_index": j,
                    "target": target,
                    "source": role,
                    "position": position,
                    "noise_seed": seed,
                    "k": 2,
                    "site": row["site"],
                }

                def apply(sigma):
                    return corrupt(a, "noise", sigma / 0.20, seed, mask)

                cells = [
                    {**base, "sigma": sigma, "achieved_snr_db": snr(a, apply(sigma), mask)}
                    for sigma in cfg["budget"]["sigmas"]
                ]
                if target == 1 and role == 0:
                    for target_snr in cfg["budget"]["snr_db"]:
                        cells.append(
                            {
                                **base,
                                "target_snr_db": target_snr,
                                **match_snr(a, mask, target_snr, apply),
                            }
                        )
                for family in cfg["budget"]["families"]:
                    for severity in cfg["budget"]["severities"]:
                        cells.append(
                            {
                                **base,
                                "family": family,
                                "severity": severity,
                                "noise_seed": stable_seed(
                                    cfg["seed"], row["subject"], j, target, position, family
                                ),
                            }
                        )
                yield base, cells


def run(cfg):
    torch.set_num_threads(cfg["runtime"]["threads"])
    endpoint = cfg["budget"]["endpoint"]
    model, checkpoint = load_model(cfg, Path(cfg["budget"]["checkpoints"][endpoint]))
    if checkpoint["step"] != int(endpoint):
        raise ValueError("Checkpoint step does not match the requested endpoint")
    patients = subject_groups(cfg)[cfg["evaluation"]["split"]]
    out = output_path(cfg, "budget")
    out.mkdir(parents=True, exist_ok=True)
    destination = out / f"IXI_{endpoint}.jsonl"
    temporary = destination.with_suffix(".jsonl.partial")
    if destination.exists() or temporary.exists():
        raise ValueError("Budget output already exists; select a separate --out")
    start, count, timings = time.monotonic(), 0, []
    timed_patients = {r["subject"] for r in patients[: cfg["budget"]["timing_patients"]]}
    for row in patients:
        images, masks, _ = load_subject(cfg, row["subject"])
        timed = False
        for base, cells in make_cells(cfg, row, images, masks):
            j, target, position = base["slice_index"], base["target"], base["position"]
            names = [i for i in range(3) if i != target]
            source = np.array(images[j, names], dtype=np.float32)
            truth, mask = images[j, target], np.array(masks[j], bool)
            clean = metrics(predict(model, source[None], target)[0], truth, mask)
            drop = metrics(predict(model, source[None, [1 - position]], target)[0], truth, mask)
            for cell in cells:
                common = {**cell, "endpoint": endpoint, "model": "ixi", "seed": cfg["seed"]}
                if "target_snr_db" in cell and not cell["reachable"]:
                    append(temporary, {**common, "status": "UNREACHABLE"})
                    continue
                family = cell.get("family", "noise")
                severity = cell.get("severity", cell.get("sigma", 0) / 0.20)
                bad = source.copy()
                bad[position] = corrupt(
                    source[position], family, severity, cell["noise_seed"], mask
                )
                keep = metrics(predict(model, bad[None], target)[0], truth, mask)
                append(
                    temporary,
                    {
                        **common,
                        "status": "COMPLETE",
                        "keep": keep,
                        "drop": drop,
                        "clean": clean,
                        "U": {m: drop[m] - keep[m] for m in keep},
                        "H": {m: clean[m] - keep[m] for m in keep},
                        "V": {m: clean[m] - drop[m] for m in keep},
                    },
                )
                count += 1
            if cfg["budget"]["timing"] and row["subject"] in timed_patients and not timed:
                timings.extend(
                    time_case(cfg, model, source, target, position, row["subject"], base["case_id"])
                )
                timed = True
        print("Budget evaluation", endpoint, row["subject"], flush=True)
    temporary.replace(destination)
    if timings:
        device = next(model.parameters()).device
        save(
            out / f"IXI_{endpoint}_latency_raw.json",
            {
                "samples": timings,
                "gpu": {"name": torch.cuda.get_device_name(device)},
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "LSO": "undefined_K2",
            },
        )
    report = {
        "endpoint": endpoint,
        "completed_rows": count,
        "elapsed_seconds": time.monotonic() - start,
    }
    save(out / f"IXI_{endpoint}_run.json", report)
    return report


def main(argv=None):
    cfg, args = parse_config(__doc__, argv)
    if args.checkpoint:
        cfg["budget"]["checkpoints"][cfg["budget"]["endpoint"]] = args.checkpoint
    run(cfg)


if __name__ == "__main__":
    main()
