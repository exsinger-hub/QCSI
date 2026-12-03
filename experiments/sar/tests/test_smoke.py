"""CPU smoke test for both SAR architectures and every release step."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from experiments.sar.analyze import analyze
from experiments.sar.analyze_zerofill import analyze_zero_fill
from experiments.sar.data import load_config
from experiments.sar.e4_bootstrap_10000 import run_e4
from experiments.sar.evaluate import evaluate_native
from experiments.sar.evaluate_zerofill import evaluate_zero_fill
from experiments.sar.fidelity import run_fidelity
from experiments.sar.train import train


torch.set_num_threads(1)


def _fixture(root: Path) -> Path:
    processed = root / "proc"
    rois = [f"spring_{i}" for i in range(1, 6)]
    rng = np.random.default_rng(17)
    for index, roi in enumerate(rois):
        folder = processed / roi
        folder.mkdir(parents=True)
        np.save(folder / "sar.npy", rng.random((1, 2, 32, 32), dtype=np.float32).astype(np.float16))
        cloudy = (rng.random((1, 13, 32, 32)) * 8000).astype(np.int16)
        target = np.clip(cloudy.astype(np.int32) + 300, 0, 10000).astype(np.int16)
        np.save(folder / "cloudy.npy", cloudy)
        np.save(folder / "target.npy", target)
        np.save(folder / "cloud.npy", np.asarray([[0.7, 0.6, 0.6 if index % 2 == 0 else 0.05]], np.float32))
        (folder / "patches.txt").write_text("p1\n")
        (folder / "done").write_text("1")
    split = {
        "official": {"train": [rois[0], rois[1], rois[2]], "validation": [rois[3]], "test": [rois[4]]},
        "folds": [[roi] for roi in rois], "seed": 2027,
    }
    split_file = root / "splits.json"
    split_file.write_text(json.dumps(split, indent=1))
    return split_file


@pytest.mark.parametrize(
    "architecture,model",
    [
        ("unet", {"widths": [16, 16, 32, 64], "blocks": 1}),
        ("transformer", {"widths": [16, 32], "depths": [1, 1], "patch_size": 4, "window": 4}),
    ],
)
def test_cpu_pipeline(architecture: str, model: dict, tmp_path: Path) -> None:
    # Prefer the configured temporary volume; pytest's isolated directory is a
    # portable fallback when that volume is not mounted in a CI job.
    temp_root = Path(os.environ.get("LSO_TEMP", str(tmp_path)))
    base = temp_root / f"lso_sar_smoke_{os.getpid()}_{architecture}"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    try:
        split_file = _fixture(base)
        output = base / "runs"
        result_file = base / "sar_results.json"
        zero_file = base / "zerofill.json"
        e4_file = base / "e4_bootstrap_10000.json"
        fidelity_file = base / "fidelity_patch_bootstrap.json"
        config = {
            "architecture": architecture,
            "data_root": str(base),
            "source_dir": "normalized",
            "processed_dir": "proc",
            "split_file": str(split_file),
            "out": str(output),
            "device": "cpu",
            "seed": 0,
            "iterations": 1,
            "batch_size": 1,
            "workers": 0,
            "eval_workers": 0,
            "eval_batch_size": 1,
            "eval_every": 1,
            "amp": False,
            "selected_step": 1,
            "model": model,
            "bootstrap_draws": 20,
            "e4_bootstrap_draws": 10,
            "min_roi_primary": 1,
            "min_roi_curve": 1,
            "analysis": {"selected_step": 1},
        }
        config_file = base / "config.yaml"
        config_file.write_text(yaml.safe_dump(config, sort_keys=False))
        cfg = load_config(config_file)

        train(cfg, "official")
        # Cross-fitting uses the same file format; copying the one-step fixture
        # keeps this test under two minutes while still exercising every fold.
        checkpoint = output / "official" / "ckpt_1.pt"
        for fold in range(5):
            fold_dir = output / f"fold{fold}"
            fold_dir.mkdir(parents=True)
            shutil.copy2(checkpoint, fold_dir / "ckpt_1.pt")
        evaluate_native(cfg, "official", "test", step=1)
        for fold in range(5):
            evaluate_native(cfg, f"fold{fold}", "test", step=1)
        for fold in range(5):
            evaluate_zero_fill(cfg, fold, step=1)
        analyze(cfg, step=1, result_file=str(result_file), allow_partial=True, draws=20, e4_draws=10)
        analyze_zero_fill(cfg, step=1, result_file=str(zero_file), allow_partial=True, draws=20)
        run_e4(cfg, step=1, draws=10, result=str(e4_file), allow_partial=True)
        run_fidelity(cfg, step=1, result=str(fidelity_file), draws=10)

        summary = json.loads(result_file.read_text())
        assert summary["n_patches"] == 5
        assert "E1_opt_deletion_dssim_highcloud" in summary
        assert "E4_detection" in summary
        assert "E6_official_test_keepall" in summary
        zero = json.loads(zero_file.read_text())
        assert set(("optical_all", "optical_highcloud", "sar_all", "sar_highcloud")) <= set(zero)
        extra = json.loads(e4_file.read_text())
        assert architecture in extra["architectures"]
        fidelity = json.loads(fidelity_file.read_text())
        assert architecture in fidelity["architectures"]
    finally:
        shutil.rmtree(base, ignore_errors=True)

