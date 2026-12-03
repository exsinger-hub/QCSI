"""CPU integration tests using synthetic NIfTI files in the official archive layout."""

import copy
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from experiments.ixi import (
    analyze,
    analyze_budget,
    compare_augmentation,
    decompose,
    evaluate,
    preprocess,
    split,
    train,
)
from experiments.ixi import statistics
from experiments.ixi.common import (
    FAMILIES,
    MODS,
    corrupt,
    metrics,
    read,
    rows,
    sample_indices,
)
from experiments.ixi.config import data_path, load_config, output_path
from experiments.ixi.model import SetSynth, torch_ssim

BASE = Path(__file__).resolve().parents[1]


def make_archives(cfg):
    import SimpleITK as sitk

    destination = data_path(cfg, "downloads")
    destination.mkdir(parents=True)
    from scipy.ndimage import gaussian_filter

    z, y, x = np.mgrid[:40, :40, :40]
    support = ((x - 19.5) / 15) ** 2 + ((y - 19.5) / 16) ** 2 + ((z - 19.5) / 15) ** 2 < 1
    texture = gaussian_filter(np.random.default_rng(19).normal(size=support.shape), 1.0)
    anatomy = 100 + 20 * np.sin(x / 3) + 15 * np.cos(y / 4) + z + 80 * texture
    anatomy += 40 * ((x - 16) ** 2 + (y - 18) ** 2 + (z - 22) ** 2 < 25)
    for mod_index, mod in enumerate(MODS):
        with tarfile.open(destination / f"IXI-{mod}.tar", "w") as archive:
            for index in range(10):
                image = np.where(support, anatomy * (1 + 0.1 * mod_index), 0).astype(np.float32)
                path = destination / f"IXI{index:03d}-HH-1234-{mod}.nii.gz"
                sitk.WriteImage(sitk.GetImageFromArray(image), str(path))
                archive.add(path, arcname=path.name)
                path.unlink()


@pytest.fixture(scope="module")
def pipeline():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix=".smoke-", dir=BASE) as directory:
        root = Path(directory)
        cfg = load_config(BASE / "configs" / "paper.yaml")
        cfg["paths"].update(data_root=str(root / "data"), out=str(root / "original"))
        cfg["dataset"].update(verify_archives=False, minimum_test_subjects=2)
        cfg["runtime"].update(device="cpu", precision="fp32", threads=1, inference_batch=4)
        cfg["preprocessing"].update(
            workers=1,
            image_size=16,
            minimum_mask_voxels=100,
            minimum_slice_pixels=1,
            minimum_slices=1,
        )
        cfg["training"].update(
            batch_size=2,
            microbatch=1,
            max_steps=2,
            validation_every=2,
            validation_slices=1,
            fixed_endpoint=True,
            log_every=1,
        )
        cfg["evaluation"].update(slices=1, calibration_slices=1, targets=[1], severities=[1.0])
        cfg["statistics"]["draws"] = 8
        cfg["budget"].update(
            timing=False, sigmas=[0.05], snr_db=[30.0], families=["bias"], severities=[1.0]
        )
        config = root / "smoke.yaml"
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        args = ["--config", str(config), "--device", "cpu"]
        make_archives(cfg)
        split.main(args)
        preprocess.main(args)
        train.main(args)
        evaluate.main(args)
        analyze.main(args)
        decompose.main(args)
        yield cfg, root


def test_end_to_end(pipeline):
    cfg, _ = pipeline
    manifest = read(data_path(cfg, "split"))
    assert manifest["counts"]["train"]["HH"] == 7
    assert manifest["counts"]["val"]["HH"] == 1
    assert manifest["counts"]["test"]["HH"] == 2
    assert len(read(data_path(cfg, "eligible"))["subjects"]) == 10
    report = read(output_path(cfg, "train") / "training.json")
    assert report["steps"] == 2
    assert report["stop_reason"] == "fixed_endpoint_complete"
    records = [
        row
        for path in sorted(output_path(cfg, "evaluation").glob("IXI*.jsonl"))
        for row in rows(path)
    ]
    assert len(records) == 2 * 1 * (1 + 2 * 8) * 2
    assert {r["family"] for r in records} == {"natural", *FAMILIES}
    for row in records:
        assert (
            row["utility_remove"]["ssim_brain"]
            == row["remove"]["ssim_brain"] - row["keep"]["ssim_brain"]
        )
        if row["family"] == "natural":
            assert row["clean_addition"]["ssim_brain"] == -row["utility_remove"]["ssim_brain"]
    out = output_path(cfg, "analysis")
    detection = read(out / "detection.json")
    assert len(detection) == 8
    assert all(r["source_attribution"]["relational"]["auroc"] == 0.5 for r in detection)
    decomposition = read(out / "ixi_decomposition.json")
    assert decomposition["identity_max_abs_error"] < 1e-12
    assert decomposition["counts"]["synthetic_designated_rows"] == 32
    for kind in ("natural", "synthetic"):
        cv = read(out / kind / "benefit_cv.json")
        assert set(cv) == {"folds", "models", "n_folds", "pilot"}
        assert cv["n_folds"] == 2
        for model in cv["models"].values():
            for fold in model["folds"]:
                assert not set(fold["train_patients"]) & set(fold["test_patients"])


def test_augmentation_and_budget(pipeline):
    cfg, root = pipeline
    augmented = copy.deepcopy(cfg)
    augmented["paths"]["out"] = str(root / "augmented")
    augmented["paths"]["baseline_evaluation"] = str(output_path(cfg, "evaluation"))
    augmented["training"]["augmentation"] = True
    train.run(augmented)
    evaluate.run(augmented)
    result = compare_augmentation.run(augmented)
    assert result["n_patients"] == 2
    assert result["identity_max_abs_error"] < 1e-12
    assert result["groups"]["overall"]["n_rows"] == 32
    from experiments.ixi import budget

    comparison = copy.deepcopy(cfg)
    comparison["paths"]["out"] = str(root / "budget")
    comparison["budget"]["endpoint"] = "2"
    comparison["budget"]["checkpoints"]["2"] = str(output_path(cfg, "checkpoint"))
    budget.run(comparison)
    raw = output_path(comparison, "budget") / "IXI_2.jsonl"
    comparison["paths"]["short_budget"] = str(raw)
    comparison["paths"]["long_budget"] = str(raw)
    analyze_budget.run(comparison)
    cells = read(output_path(comparison, "analysis") / "IXI_2_cells.json")
    assert "sigma=0.05|position=pooled|overall" in cells["primary_cells"]
    assert any(name.startswith("snr=30") for name in cells["cells"])
    paired = read(output_path(comparison, "analysis") / "A2_ixi_paired.json")["cells"]
    assert all(cell["U"]["ssim_brain"]["estimate"] == 0 for cell in paired.values())


def test_model_and_metric_contracts():
    torch.set_num_threads(1)
    torch.manual_seed(2027)
    model = SetSynth().eval()
    assert sum(p.numel() for p in model.parameters()) == 8976641
    assert "encoder._fallback.net.0.weight" in model.state_dict()
    x = torch.rand(2, 2, 1, 16, 16)
    with torch.inference_mode():
        np.testing.assert_allclose(model(x, 0), model(x.flip(1), 0), rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            model(x, 0, torch.tensor([[1.0, 0.0], [1.0, 0.0]])),
            model(x[:, :1], 0),
            rtol=0,
            atol=1e-6,
        )
        with pytest.raises(ValueError, match="empty"):
            model(x, 0, torch.zeros(2, 2))
    a = np.random.default_rng(17).random((32, 32)).astype(np.float32)
    mask = a > 0.25
    assert metrics(a, a, mask)["ssim_brain"] == pytest.approx(1.0)
    assert metrics(a, a, mask)["psnr_brain"] == 120.0
    from experiments.ixi.common import ssim_map

    actual = torch_ssim(
        torch.from_numpy(a)[None, None], torch.from_numpy(a * 0.5)[None, None]
    ).numpy()[0, 0]
    np.testing.assert_allclose(actual[5:-5, 5:-5], ssim_map(a, a * 0.5)[5:-5, 5:-5], atol=1e-5)
    assert sample_indices(11, 8) == [0, 1, 3, 4, 6, 7, 9, 10]


def test_corruption_reference_values():
    reference = read(BASE / "tests" / "corruption_reference.json")
    y, x = np.mgrid[:256, :256]
    mask = (x - 128) ** 2 + (y - 128) ** 2 < 80**2
    image = np.where(mask, 0.5 + 0.2 * np.sin(x / 7), 0).astype(np.float32)
    donor = np.roll(image, 30, axis=0)
    for family, expected in reference.items():
        result = corrupt(image, family, 1.0, 2027, mask, donor).astype(np.float64)
        assert result.sum() == pytest.approx(expected["sum"], abs=1e-5, rel=1e-9)
        assert (result**2).sum() == pytest.approx(expected["squared_sum"], abs=1e-5, rel=1e-9)


def test_bootstrap_and_site_statistics():
    import pandas as pd

    statistics.DRAWS = 20
    statistics.SEED = 2027
    data = pd.DataFrame(
        {
            "subject": np.repeat(["a", "b", "c", "d", "e", "f"], 4),
            "site": np.repeat(["Guys", "Guys", "HH", "HH", "IOP", "IOP"], 4),
            "source": "T1",
            "target": "T2",
            "injected": np.tile([0, 1, 0, 1], 6),
            "unary": np.tile([0.0, 1.0, 0.1, 0.9], 6),
            "relational": np.tile([0.1, 0.1, 0.9, 0.9], 6),
            "utility_remove_ssim_brain": np.arange(24) / 1000,
        }
    )
    result = statistics.paired_auc(data)
    assert result["unary"]["auroc"] == 1.0
    assert result["relational"]["ci95"] == [0.5, 0.5]
    result, boot = statistics.auc_boot(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], ["negative"] * 2 + ["positive"] * 2
    )
    assert 0 < result["valid_bootstrap_draws"] < 20
    assert np.isnan(boot).any()
    comparisons = analyze.site_comparisons(data)
    assert len(comparisons) == 6
    assert comparisons[0]["patients_a"] == comparisons[0]["patients_b"] == 2
    assert len(set(analyze.fold_map(data, 5).values())) == 5
