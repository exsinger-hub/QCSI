"""CUDA timings used by results/checkpoints_mixtures/IXI_*_latency.json."""

import time

import torch

from .common import ssim_map
from .model import precision_context, predict


def time_case(cfg, model, source, target, position, patient, case_id):
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("Published device timings require CUDA; set budget.timing: false on CPU")
    settings, records = cfg["budget"], []
    x = torch.as_tensor(source[None, :, None], device=device)
    single = [x[:, [i]] for i in range(2)]
    with torch.inference_mode(), precision_context(model):
        for label, tasks in (("keep_all", [x]), ("relational", single)):
            for _ in range(settings["warmup"]):
                for inp in tasks:
                    model(inp, target)
            torch.cuda.synchronize(device)
            for repetition in range(settings["repetitions"]):
                start = time.perf_counter()
                tasks = [
                    torch.as_tensor(
                        source[None, :, None] if label == "keep_all" else source[None, [i], None],
                        device=device,
                    )
                    for i in range(1 if label == "keep_all" else 2)
                ]
                torch.cuda.synchronize(device)
                preparation = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                pred = [model(inp, target) for inp in tasks]
                b.record()
                torch.cuda.synchronize(device)
                milliseconds, wall = a.elapsed_time(b), (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                images = [p[:, 0].float().cpu().numpy() for p in pred]
                transfer = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                if label == "relational":
                    ssim_map(images[0][0], images[1][0])
                metric_ms = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                predict(model, source[None, [1 - position]], target)
                torch.cuda.synchronize(device)
                action = (time.perf_counter() - start) * 1000
                records.append(
                    {
                        "patient": patient,
                        "case_id": case_id,
                        "policy": label,
                        "k": 2,
                        "repetition": repetition,
                        "forwards": len(tasks),
                        "batch_size": 1,
                        "input_preparation_wall_ms": preparation,
                        "device_forward_ms": milliseconds,
                        "forward_wall_ms": wall,
                        "output_transfer_ms": transfer,
                        "metric_wall_ms": metric_ms,
                        "action_forward_wall_ms": action,
                        "scoring_plus_action_wall_ms": preparation
                        + wall
                        + transfer
                        + metric_ms
                        + action,
                        "precision": (
                            "BF16 autocast, FP32 parameters"
                            if cfg["runtime"]["precision"] == "bf16"
                            else "FP32"
                        ),
                        "warmup_repetitions": settings["warmup"],
                    }
                )
    return records
