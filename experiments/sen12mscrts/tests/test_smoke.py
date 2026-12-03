"""CPU tests using tiny GeoTIFFs in the official 30-date directory layout."""

import copy
import csv
import io
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
import yaml
from rasterio.transform import from_origin

from experiments.sen12mscrts import analyze, evaluate, prepare, train
from experiments.sen12mscrts.common import mask_for, norm_sar
from experiments.sen12mscrts.data import Patches, mapped_shard, packed_index
from experiments.sen12mscrts.download import extract, verify
from experiments.sen12mscrts.endpoints import compute
from experiments.sen12mscrts.model import SetFuseUNet
from experiments.sen12mscrts.statistics import Statistics, signed_shapley, utility

PACKAGE = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace():
    folder = PACKAGE / "tests/.tmp"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as name:
        yield Path(name)
        mapped_shard.cache_clear()
        packed_index.cache_clear()


def full_config():
    return yaml.safe_load((PACKAGE / "configs/full.yaml").read_text())


def write_tiff(filename, values):
    filename.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        filename,
        "w",
        driver="GTiff",
        dtype="float32",
        height=values.shape[-2],
        width=values.shape[-1],
        count=len(values),
        crs="EPSG:4326",
        transform=from_origin(10, 20, 0.001, 0.001),
    ) as dataset:
        dataset.write(values.astype(np.float32))


def synthetic_config(workspace):
    cfg = full_config()
    cfg.update(
        data_root=str(workspace / "data"), out=str(workspace / "run"), device="cpu", threads=1
    )
    cfg["model"] = {"width": [16, 32], "blocks": 1}
    cfg["prepare"].update(image_size=16, workers=0, shard_size=2, cloud_threads=1)
    cfg["train"].update(
        steps=2,
        global_batch=2,
        microbatch=1,
        precision="fp32",
        workers=0,
        validation_workers=0,
        validation_every=1,
        validation_cap=2,
        block_size=1,
        shuffle_buffer=2,
        warmup_steps=1,
    )
    cfg["evaluate"].update(batch_size=1, workers=0, precision="fp32")
    cfg["analysis"]["bootstrap_draws"] = 32
    selected = {
        "train": ["ROIs0000/0", "ROIs0000/1"],
        "val": ["ROIs0000/2", "ROIs0000/3", "ROIs0000/4"],
        "test": ["ROIs0000/5", "ROIs0000/6", "ROIs0000/7"],
    }
    split_file = workspace / "splits.json"
    split_file.write_text(json.dumps({"selected": selected}))
    cfg["paths"]["splits"] = str(split_file)
    cfg["paths"]["published_context"] = str(PACKAGE / "published_context.json")
    raw = Path(cfg["data_root"]) / cfg["paths"]["raw"]
    rng = np.random.default_rng(17)
    for index, roi in enumerate(sum(selected.values(), [])):
        radar = rng.uniform(-24, -1, (2, 16, 16)).astype(np.float32)
        write_tiff(raw / roi / "S1/0/S1_2020-01-01_patch_0.tif", radar)
        for date in range(30):
            # Vegetation-like clear spectra and three bright cloud stand-ins.
            spectrum = np.array(
                [0.01, 0.04, 0.05, 0.03, 0.1, 0.2, 0.3, 0.35, 0.37, 0.05, 0.001, 0.18, 0.1],
                dtype=np.float32,
            )
            optical = spectrum[:, None, None] * 10000 + rng.uniform(-10, 10, (13, 16, 16)).astype(
                np.float32
            )
            if date in (1, 2, 3):
                optical += 6000 + index * 25
                optical[7] += 1500
                optical[11] -= 2500
            write_tiff(raw / roi / f"S2/{date}/S2_2020-01-{date + 1:02d}_patch_0.tif", optical)
    filename = workspace / "tiny.yaml"
    filename.write_text(yaml.safe_dump(cfg))
    return cfg, filename


def test_pipeline_on_official_tiff_layout(workspace):
    torch.set_num_threads(1)
    cfg, filename = synthetic_config(workspace)
    arguments = ["--config", str(filename)]
    prepare.main(arguments)
    dataset = Patches(cfg, "test")
    assert len(dataset) == 3
    first = dataset.index[0]
    assert first["target_index"] not in first["input_indices"]
    assert first["sar_index"] == 0
    assert first["s2cloudless_coverage"][first["target_index"]] <= 0.001
    raw_file = Path(cfg["data_root"]) / "raw" / first["paths"]["sar"]
    with rasterio.open(raw_file) as source:
        expected = norm_sar(source.read()).astype(np.float16).astype(np.float32)
    np.testing.assert_array_equal(dataset[0][0].numpy(), expected)
    train.main(arguments)
    output = Path(cfg["out"])
    state = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    assert sum(state["subset_counts"]) == state["step"] * cfg["train"]["global_batch"]
    assert state["step"] in (1, 2)
    for split in ("val", "test"):
        evaluate.main(arguments + ["--split", split, "--device", "cpu"])
    analyze.main(arguments)
    result = json.loads((output / "N1_results.json").read_text())
    assert result["n_roi"] == 3 and result["n_patches"] == 3
    assert set(k[:2] for k in result if k.startswith("E")) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    with np.load(output / "eval_test.npz", allow_pickle=False) as arrays:
        assert arrays["ssim"].shape == (3, 15)
        assert arrays["zero_ssim"].shape == (3, 3)
        assert arrays["relation"].shape == (3, 4)
        assert arrays["ssim"].dtype == np.float32
        expected_utility = arrays["ssim"][:, 12] - arrays["ssim"][:, 14]
        np.testing.assert_array_equal(utility(arrays)[:, 1], expected_utility)
    for file in ("patch_fidelity.json", "cross_testbed_row.json"):
        assert json.loads((output / file).read_text())
    with (output / "per_roi_endpoints.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert set(rows[0]) == {"field", "roi", "mean", "n_units"}
    assert all(int(row["n_units"]) >= 1 for row in rows)
    train_rois = {row["roi"] for row in Patches(cfg, "train").index}
    assert train_rois.isdisjoint({row["roi"] for row in dataset.index})


def test_date_selection_and_grid_boundaries():
    coverage = np.zeros(30)
    coverage[[1, 7, 8, 20]] = 0.2
    assert prepare.date_selection(coverage) == ([1, 7, 8], 0, False)
    coverage[:] = 0.5
    assert prepare.date_selection(coverage) is None
    coverage[:] = 0
    coverage[0] = 0.001
    assert prepare.date_selection(coverage) == ([0, 2, 3], 1, True)
    grid = {
        "crs": "EPSG:4326",
        "width": 16,
        "height": 16,
        "transform": list(from_origin(10, 20, 1, 1)),
    }
    shifted = {**grid, "transform": list(from_origin(10.49, 20, 1, 1))}
    assert prepare.verify_native_pairing(grid, shifted)["resampling_applied"] is False
    shifted["transform"] = list(from_origin(10.5, 20, 1, 1))
    with pytest.raises(prepare.GridMismatch):
        prepare.verify_native_pairing(grid, shifted)
    with pytest.raises(prepare.GridMismatch):
        prepare.verify_native_pairing({**grid, "crs": None}, grid)


def test_native_subsets_and_checkpoint_keys():
    torch.set_num_threads(1)
    torch.manual_seed(2027)
    full = SetFuseUNet()
    assert sum(p.numel() for p in full.parameters()) == 16787021
    assert {"stems.0.weight", "enc.0.0.c1.weight", "film.3.weight", "head.weight"} <= set(
        full.state_dict()
    )
    del full
    model = SetFuseUNet(width=(16, 32), blocks=1).eval()
    copy_model = SetFuseUNet(width=(16, 32), blocks=1).eval()
    copy_model.load_state_dict(model.state_dict(), strict=True)
    sar, optical = torch.randn(1, 2, 16, 16), torch.randn(1, 3, 13, 16, 16)
    with torch.no_grad():
        for code in range(1, 16):
            pred = model(sar, optical, mask_for(code, 1, "cpu"))
            assert pred.shape == (1, 13, 16, 16) and torch.isfinite(pred).all()
        mask = mask_for(3, 1, "cpu")
        absent = optical.clone()
        absent[:, 1:] = float("nan")
        torch.testing.assert_close(
            model(sar, optical, mask), model(sar, absent, mask), rtol=0, atol=0
        )
        order = [2, 0, 1]
        mask = mask_for(13, 1, "cpu")
        permuted = torch.cat([mask[:, :1], mask[:, 1:][:, order]], 1)
        torch.testing.assert_close(
            model(sar, optical, mask), model(sar, optical[:, order], permuted), rtol=0, atol=0
        )
        with pytest.raises(ValueError):
            model(sar, optical, mask_for(0, 1, "cpu"))


def test_roi_weighting_auc_and_shapley():
    cfg = full_config()
    cfg["analysis"]["bootstrap_draws"] = 64
    stats = Statistics(cfg)
    result = stats.effect(["a", "b", "b", "c", "c", "c"], [0, 1, 1, 2, 2, 2])
    assert result["mean"] == 1 and result["n_units"] == 6
    assert stats.effect(["a"], [1])["ci95"] is None
    record, _ = stats.auc(["a", "a", "b", "b", "c", "c"], [0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1])
    assert record["auroc"] == 0.5 and record["ci95"] == [0.5, 0.5]
    assert stats.auc(["a"], [1], [1])[0]["auroc"] is None
    contributions = np.array([0.1, 0.05, -0.03, 0.02])
    qualities = np.array(
        [
            [
                0.4 + sum(contributions[i] for i in range(4) if code & (1 << i))
                for code in range(1, 16)
            ]
        ]
    )
    np.testing.assert_allclose(signed_shapley(qualities, [0.4]), -contributions[None], atol=1e-15)


def test_validation_only_predictors_and_schema():
    cfg = full_config()
    cfg["analysis"]["bootstrap_draws"] = 32
    rng = np.random.default_rng(8)

    def arrays(prefix):
        data = {
            metric: rng.uniform(0.1, 0.9, (9, 15)).astype("float32")
            for metric in ("ssim", "psnr", "sam", "mae", "rmse")
        }
        data.update(
            {
                f"zero_{metric}": rng.uniform(0.1, 0.9, (9, 3)).astype("float32")
                for metric in ("ssim", "psnr", "sam", "mae", "rmse")
            }
        )
        data.update(
            roi=np.repeat([prefix + str(i) for i in range(3)], 3),
            cloud_fraction=rng.uniform(0, 1, (9, 3)),
            cloud_score=rng.uniform(0, 1, (9, 3)),
            relation=rng.uniform(0, 1, (9, 4)),
            empty_ssim=np.zeros(9, dtype="float32"),
        )
        return data

    val, test = arrays("val"), arrays("test")
    stats = Statistics(cfg)
    result = compute(test, val, stats)
    fitted = result["E5_harm_detection_and_benefit_prediction"]["benefit_prediction"]
    assert fitted["status"] == "complete"
    changed = copy.deepcopy(test)
    changed["ssim"] = 1 - changed["ssim"]
    second = stats.learned_benefit(val, changed)
    for name in ("unary", "relational", "combined"):
        assert fitted["models"][name]["coef"] == second["models"][name]["coef"]
        assert (
            fitted["models"][name]["standardization_mean"]
            == second["models"][name]["standardization_mean"]
        )
    result.update(n_roi=3, n_patches=9)
    row = analyze.cross_testbed_row(result, stats)
    assert set(row) == {
        "id",
        "label",
        "policy",
        "detection_channel",
        "metrics",
        "n_roi",
        "n_patches",
        "natural_K",
        "definitions",
        "omitted",
    }
    assert row["policy"] is None


def test_archive_selection_and_checksum_failure(workspace):
    archive = workspace / "data.tar.gz"
    members = [
        "folder/ROIs0000/1/S1/0/S1_2020-01-01_patch_0.tif",
        "folder/ROIs0000/1/S1/1/S1_2020-01-02_patch_0.tif",
        "folder/ROIs0000/2/S1/0/S1_2020-01-01_patch_0.tif",
    ]
    with tarfile.open(archive, "w:gz") as tar:
        for name in members:
            info = tarfile.TarInfo(name)
            info.size = 4
            tar.addfile(info, io.BytesIO(b"test"))
    counts = extract(archive, workspace / "raw", {"ROIs0000/1"}, "s1")
    assert counts == {"ROIs0000/1": 1}
    assert len(list((workspace / "raw").rglob("*.tif"))) == 1
    with pytest.raises(ValueError, match="SHA-512 mismatch"):
        verify(archive, "0" * 128)
