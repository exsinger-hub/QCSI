"""Patient-balanced clean or augmented training with validation-only selection."""

from __future__ import annotations
import random
import time
import numpy as np
import torch
from .common import read, save, append, load_subject, sample_indices, metrics, subject_groups
from .config import output_path, parse_config
from .model import SetSynth, configure_model, precision_context, torch_ssim, predict
from .augmentation import corrupt_slice


def seed_all(cfg):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(cfg["runtime"]["threads"])
    torch.backends.cudnn.benchmark = True


class Sampler:
    def __init__(self, cfg, rows):
        self.cfg = cfg
        self.device = cfg["runtime"]["device"]
        self.rng = np.random.default_rng(cfg["seed"])
        self.rows = rows
        self.aug_rng = np.random.default_rng(cfg["seed"])
        self.data = {r["subject"]: load_subject(cfg, r["subject"]) for r in rows}

    def batch(self, n=8):
        xs = []
        ys = []
        tids = []
        pres = []
        for _ in range(n):
            row = self.rows[int(self.rng.integers(len(self.rows)))]
            images, _, _ = self.data[row["subject"]]
            arr = np.array(images[int(self.rng.integers(len(images)))], dtype=np.float32)
            if self.rng.random() < 0.5:
                arr = arr[:, :, ::-1].copy()
            if self.rng.random() < 0.5:
                arr = arr[:, ::-1, :].copy()
            target = int(self.rng.integers(3))
            source = [i for i in range(3) if i != target]
            nsource = int(self.rng.integers(1, 3))
            self.rng.shuffle(source)
            present = [1.0, float(nsource == 2)]
            pair = arr[source].copy()
            if self.cfg["training"]["augmentation"]:
                for slot in range(nsource):
                    pair[slot], _ = corrupt_slice(
                        pair[slot], self.aug_rng, p=self.cfg["training"]["augmentation_probability"]
                    )
            xs.append(pair)
            ys.append(arr[target])
            tids.append(target)
            pres.append(present)
        return (
            torch.as_tensor(np.array(xs)[:, :, None], device=self.device),
            torch.as_tensor(np.array(ys)[:, None], device=self.device),
            torch.as_tensor(tids, device=self.device),
            torch.as_tensor(pres, device=self.device),
        )


def validate(cfg, model, rows, slices=8):
    model.eval()
    patient = []
    for row in rows:
        images, masks, _ = load_subject(cfg, row["subject"])
        ids = sample_indices(len(images), slices)
        arr = np.array(images[ids], dtype=np.float32)
        mask = np.array(masks[ids], dtype=bool)
        scores = []
        for target in range(3):
            source = [i for i in range(3) if i != target]
            for subset in ([source[0]], [source[1]], source):
                pred = predict(model, arr[:, subset], target)
                for j in range(len(ids)):
                    scores.append(metrics(pred[j], arr[j, target], mask[j])["ssim_brain"])
        patient.append(
            {"subject": row["subject"], "site": row["site"], "ssim_brain": float(np.mean(scores))}
        )
    model.train()
    return {
        "patient_macro_ssim": float(np.mean([r["ssim_brain"] for r in patient])),
        "patients": patient,
    }


def atomic_checkpoint(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def run(cfg, resume=False):
    seed_all(cfg)
    options = cfg["training"]
    groups = subject_groups(cfg)
    if len(groups["test"]) < cfg["dataset"]["minimum_test_subjects"]:
        raise ValueError("Too few test subjects")
    batch = options["batch_size"]
    microbatch = options["microbatch"]
    if microbatch < 1 or batch % microbatch:
        raise ValueError("microbatch must divide batch_size")
    run_dir = output_path(cfg, "train")
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = run_dir / "latest.pt"
    if latest.exists() and not resume:
        raise ValueError("Existing training run; use --resume or a separate --out")
    model = configure_model(SetSynth(), cfg)
    if next(model.parameters()).device.type == "cuda" and cfg["runtime"]["precision"] == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support BF16")
    optimizer = torch.optim.Adam(model.parameters(), lr=options["lr"])
    # PyTorch reduces after bad_checks > patience: 3 means four bad checks.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=options["lr_factor"],
        patience=options["lr_patience"],
        min_lr=options["minimum_lr"],
        threshold=options["improvement"],
        threshold_mode="abs",
    )
    start_step, stale, history = 0, 0, []
    best = anchor = -float("inf")
    if resume:
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_step = checkpoint["step"]
        best, anchor, stale = checkpoint["best"], checkpoint["anchor"], checkpoint["stale"]
        history = checkpoint["history"]
    sampler = Sampler(cfg, groups["train"])
    if resume and "sampler_rng" in checkpoint:
        sampler.rng.bit_generator.state = checkpoint["sampler_rng"]
        if options["augmentation"]:
            sampler.aug_rng.bit_generator.state = checkpoint["augmentation_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if next(model.parameters()).device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    save(run_dir / "config.json", cfg)
    if start_step >= options["max_steps"]:
        return read(run_dir / "training.json")
    losses, tick = [], time.time()
    reason = "step_budget_without_saturation"
    model.train()
    for step in range(start_step + 1, options["max_steps"] + 1):
        x, y, target, present = sampler.batch(batch)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for begin in range(0, len(x), microbatch):
            sl = slice(begin, begin + microbatch)
            with precision_context(model):
                pred = model(x[sl], target[sl], present[sl])
                loss = (
                    (pred.float() - y[sl]).abs().mean() + 1 - torch_ssim(pred, y[sl]).mean()
                ) * (microbatch / batch)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            step_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), options["gradient_clip"])
        optimizer.step()
        losses.append(step_loss)
        if step % options["log_every"] == 0:
            record = {
                "step": step,
                "loss": float(np.mean(losses[-options["log_every"] :])),
                "elapsed_seconds": time.time() - tick,
                "lr": optimizer.param_groups[0]["lr"],
            }
            append(run_dir / "loss.jsonl", record)
            print(record, flush=True)
        check = step % options["validation_every"] == 0
        check |= options["fixed_endpoint"] and step == options["max_steps"]
        if check:
            val = validate(cfg, model, groups["val"], options["validation_slices"])
            score = val["patient_macro_ssim"]
            history.append({"step": step, "validation": val, "elapsed_seconds": time.time() - tick})
            if score >= anchor + options["improvement"]:
                anchor, stale = score, 0
            else:
                stale += 1
            improved = score > best
            if improved:
                best = score
            scheduler.step(score)
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "best": best,
                "anchor": anchor,
                "stale": stale,
                "history": history,
                "sampler_rng": sampler.rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "config": cfg,
            }
            if options["augmentation"]:
                payload["augmentation_rng"] = sampler.aug_rng.bit_generator.state
            atomic_checkpoint(latest, payload)
            if improved:
                atomic_checkpoint(run_dir / "best.pt", payload)
            save(run_dir / "validation.json", history)
            print("Validation", step, score, "stale", stale, flush=True)
            if (
                not options["fixed_endpoint"]
                and step >= options["minimum_steps"]
                and stale >= options["saturation_checks"]
            ):
                reason = "validation_saturated"
                break
        if time.time() - tick > options["max_seconds"]:
            reason = "time_budget_without_saturation"
            break
    if options["fixed_endpoint"] and step == options["max_steps"]:
        reason = "fixed_endpoint_complete"
    report = {
        "steps": step,
        "elapsed_seconds": time.time() - tick,
        "first50_loss": float(np.mean(losses[:50])),
        "last50_loss": float(np.mean(losses[-50:])),
        "best_validation_ssim": best,
        "stop_reason": reason,
        "saturated": reason == "validation_saturated",
        "microbatch_size": microbatch,
        "effective_batch_size": batch,
        "gradient_accumulation": batch // microbatch,
        "precision": (
            cfg["runtime"]["precision"]
            if next(model.parameters()).device.type == "cuda"
            else "fp32"
        ),
        "pilot": False,
        "checkpoint_sha256": "",
        "peak_gpu_allocated_bytes": (
            torch.cuda.max_memory_allocated()
            if next(model.parameters()).device.type == "cuda"
            else 0
        ),
        "peak_gpu_reserved_bytes": (
            torch.cuda.max_memory_reserved()
            if next(model.parameters()).device.type == "cuda"
            else 0
        ),
    }
    save(run_dir / "training.json", report)
    if reason.endswith("without_saturation"):
        raise RuntimeError("Training budget reached before validation saturation")
    return report


def main(argv=None):
    cfg, args = parse_config(__doc__, argv)
    run(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
