"""CPU end-to-end test with a temporary, interface-compatible CodeBrain clone."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from experiments.codebrain.adapter import build_prior_volume, load_codebrain_models
from experiments.codebrain.cases import clean_panel, standardize_slice, validate_cohorts
from experiments.codebrain.calibrate import unary_features
from experiments.codebrain.config import artifact, read_json, read_rows
from experiments.codebrain.corruptions import corrupt_sources
from experiments.codebrain.lso_forwards import pseudo_scores
from experiments.codebrain.metrics import metric
from experiments.codebrain.summarize import patient_mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

FAKE_CODEBRAIN = '''
import torch
from torch import nn

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.61))
        self.offset = nn.Parameter(torch.tensor([0.02, 0.03, 0.04, 0.05]))

    def forward(self, codes, encoded):
        image = encoded.mean(dim=1, keepdim=True) * self.gain
        return image + codes.mean(dim=1, keepdim=True) * 0.04 + self.offset.view(1, 4, 1, 1)

class CodeBrain(nn.Module):
    def __init__(self, args, options):
        super().__init__()
        assert options.INPUT_C == options.OUTPUT_C == 4
        self.prior_encoder = nn.Conv2d(4, 4, 1, bias=False)
        with torch.no_grad():
            self.prior_encoder.weight.copy_(torch.eye(4).view(4, 4, 1, 1))
        self.decoder = Decoder()

class CodeBrain_Grader(nn.Module):
    def __init__(self, args, options):
        super().__init__()
        self.fsq_levels = args.fsq_levels
        self.shift = nn.Parameter(torch.tensor(0.03))

    def forward(self, prior):
        outputs = []
        for count in self.fsq_levels:
            threshold = torch.arange(count - 1, device=prior.device).view(1, -1, 1, 1) / (count - 1)
            outputs.append((prior.mean(1, keepdim=True) + self.shift - threshold) * 10)
        return outputs
'''


@pytest.fixture(scope="module")
def completed_pipeline(tmp_path_factory):
    temporary = tmp_path_factory.mktemp("codebrain")
    clone = temporary / "external_model"
    (clone / "lib").mkdir(parents=True)
    (clone / "lib/__init__.py").write_text("", encoding="utf-8")
    implementation = clone / "lib/codebrain.py"
    implementation.write_text(FAKE_CODEBRAIN, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("fake_checkpoint_factory", implementation)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from types import SimpleNamespace
    architecture = dict(naf_dim=2, naf_depth=1, fsq_levels=[4, 3])
    args, options = SimpleNamespace(**architecture), SimpleNamespace(INPUT_C=4, OUTPUT_C=4)
    checkpoint = temporary / "model.pth"
    torch.save({"rec_model": module.CodeBrain(args, options).state_dict(),
                "grad_model": module.CodeBrain_Grader(args, options).state_dict()}, checkpoint)

    data = temporary / "slices"
    subjects = [f"BraTS-MEN-{i:05d}-000" for i in range(1, 6)]
    cohorts = dict(train=subjects[:2], validation=subjects[2:3], evaluation=subjects[3:])
    cohort_path = temporary / "cohort.json"
    cohort_path.write_text(json.dumps(cohorts), encoding="utf-8")
    yy, xx = np.indices((32, 32))
    for subject_index, subject in enumerate(subjects):
        for slice_k in range(4):
            mask = (xx - 15.5) ** 2 + (yy - 15.5) ** 2 < (8 + slice_k) ** 2
            for modality_index, modality in enumerate(("t1n", "t1c", "t2w", "t2f", "seg")):
                folder = data / modality / "train"
                folder.mkdir(parents=True, exist_ok=True)
                if modality == "seg":
                    image = np.zeros((32, 32), np.uint8)
                    if subject_index % 2:
                        image[14:17 + slice_k, 14:18] = 1
                else:
                    texture = .3 + .2 * np.sin(xx * .23 + modality_index * .5) ** 2 + .1 * yy / 32
                    image = np.where(mask, texture + .02 * subject_index + .01 * slice_k, .1).astype(np.float32)
                np.save(folder / f"{subject}_{modality}_slice_{slice_k:03d}.npy", image)
    config = yaml.safe_load((HERE.parent / "configs/full.yaml").read_text())
    config.update(data_root=str(data), cohort_file=str(cohort_path), reference_roles=None,
                  out=str(temporary / "configured_output"), codebrain_root=str(clone), checkpoint=str(checkpoint),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  expected_patients=dict(train=2, validation=1, evaluation=2),
                  image_size=[32, 32], border=4, threads=1, architecture=architecture, device="cpu")
    config_path = temporary / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    actual_output = temporary / "cli_output"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    for step in ("prepare", "calibrate", "intervene", "lso_forwards", "summarize"):
        process = subprocess.run(
            [sys.executable, "-m", f"experiments.codebrain.{step}", "--config", str(config_path),
             "--device", "cpu", "--out", str(actual_output)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=65,
        )
        assert process.returncode == 0, process.stdout + process.stderr
    assert not Path(config["out"]).exists()
    config["out"] = str(actual_output)
    return config


def assert_schema(actual, expected):
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            assert_schema(actual[key], expected[key])
    elif isinstance(expected, list):
        assert isinstance(actual, list)
        if expected:
            for value in actual:
                assert_schema(value, expected[0])
    else:
        assert type(actual).__name__ == expected


def test_end_to_end_outputs_and_reference_schemas(completed_pipeline):
    config = completed_pipeline
    interventions = list(read_rows(artifact(config, "interventions")))
    assert len(interventions) == 16 * 32
    assert len(list(read_rows(artifact(config, "manifest")))) == 16
    calibration = read_json(artifact(config, "calibration"))
    assert calibration["n_patients"] == 2 and calibration["n_cases"] == 16
    assert len(calibration["relational"]) == 8
    for row in interventions:
        assert row["drop"] == row["zero"] and row["zero_equals_removal"]
        for name, delta in row["delta"].items():
            assert delta == row["drop"][name] - row["keep"][name]
        assert row["designated_source"] == row["sources"][row["position"]]
        if row["severity"] == 1:
            assert len(row["lattice"]) == 2 ** row["k_inputs"] - 1
            if row["k_inputs"] == 2:
                evidence = list(row["evidence"].values())
                assert evidence[0]["relational"] == evidence[1]["relational"]
    for row in read_rows(artifact(config, "decomposition")):
        for value in row["metrics"].values():
            assert value["U"] == pytest.approx(value["H"] - value["V"], abs=1e-12)
    for position in (0, 1):
        rows = list(read_rows(artifact(config, f"lso_position{position}")))
        assert len(rows) == 8 * 16
        assert all(row["position"] == position and row["scoring_forwards"] == 9 for row in rows)
    assert len(list(read_rows(artifact(config, "clean_lso")))) == 8
    assert len(list(read_rows(artifact(config, "source_rows")))) == 8 * 16 * 2 * 3
    schemas = read_json(HERE / "fixtures/summary_schemas.json")
    assert_schema(read_json(artifact(config, "endpoints")), schemas["endpoints"])
    assert_schema(read_json(artifact(config, "position0_summary")), schemas["position0"])


def test_original_numerical_functions():
    expected = read_json(HERE / "fixtures/numerics.json")
    image = (np.arange(40 * 48).reshape(40, 48) % 97 / 96).astype(np.float32)
    image[:4] = image[-4:] = .1
    image[:, :4] = image[:, -4:] = .1
    normal = standardize_slice(image, border=4)
    assert hashlib.sha256(normal.tobytes()).hexdigest() == expected["standardized_sha256"]
    np.testing.assert_array_equal(unary_features(normal), expected["unary"])
    for cell, original in expected["corruptions"].items():
        family, severity = cell.split("|")
        sources, info = corrupt_sources({"t1n": normal, "t2w": normal}, "reference-case", family, float(severity), 0)
        assert info["corruption_seed"] == original["seed"]
        assert hashlib.sha256(sources["t1n"].tobytes()).hexdigest() == original["sha256"]
        np.testing.assert_array_equal(sources["t2w"], normal)
    prediction = np.clip(.83 * normal + .07, 0, 1).astype(np.float32)
    assert metric(prediction, normal) == expected["metrics"]
    assert metric(normal, normal, "position1")["psnr_brain"] == 120.0
    assert np.isinf(metric(normal, normal)["psnr_brain"])


def test_exact_published_calibration_case_selection():
    expected = read_json(HERE / "fixtures/numerics.json")["calibration_panel"]
    patients = defaultdict(list)
    for row in expected:
        patients[row["subject_id"]].append(row)
    for subject, rows in patients.items():
        roles = {row["slice_role"]: row["slice_k"] for row in rows}
        assert len(roles) == 3
        actual = clean_panel(subject, roles, rows[0]["lesion_eligible"])
        assert sorted(actual, key=lambda r: r["case_id"]) == sorted(rows, key=lambda r: r["case_id"])


def test_absence_target_hiding_and_lso_forward_count():
    array = np.linspace(.1, .9, 16 * 16, dtype=np.float32).reshape(16, 16)
    sources = {"t1n": array, "t1c": array * .8, "t2w": array * .6}
    prior, present = build_prior_volume(sources, "t2f")
    assert np.all(prior[:, 0] == 0) and present.tolist() == [0, 1, 1, 1]
    missing, mask = build_prior_volume({k: v for k, v in sources.items() if k != "t1c"}, "t2f")
    zero, different_mask = build_prior_volume({**sources, "t1c": np.zeros_like(array)}, "t2f")
    np.testing.assert_array_equal(missing, zero)
    assert not np.array_equal(mask, different_mask)
    with pytest.raises(ValueError):
        build_prior_volume(sources, "t1n")
    class Spy:
        def __init__(self):
            self.calls = []
        def predict(self, inputs, target):
            assert target not in inputs and target in sources
            assert 1 <= len(inputs) <= 2
            self.calls.append((list(inputs), target))
            return .7 * np.mean(list(inputs.values()), axis=0) + .03
    adapter = Spy()
    result = pseudo_scores(adapter, sources)
    assert len(adapter.calls) == 9 and not result["target_access_for_estimator"]
    assert result["residual_self"]["t1n"] == 1 - result["pseudo_keep"]["t1n"]["ssim_brain"]
    with pytest.raises(ValueError, match="three"):
        pseudo_scores(adapter, {k: v for k, v in sources.items() if k != "t1n"})
    with pytest.raises(ValueError, match="overlap"):
        validate_cohorts(dict(train=["BraTS-MEN-00001-000"], validation=["BraTS-MEN-00001-003"], evaluation=["BraTS-MEN-00002-000"]))


def test_checkpoint_keys_and_strict_loading(completed_pipeline, tmp_path):
    config = completed_pipeline
    original = torch.load(config["checkpoint"], weights_only=True)
    prefixed = {group: {"module." + name: value for name, value in state.items()} for group, state in original.items()}
    path = tmp_path / "prefixed.pth"
    torch.save(prefixed, path)
    rec, grad = load_codebrain_models(path, config["codebrain_root"], config["architecture"], "cpu")
    assert list(rec.state_dict()) == list(original["rec_model"])
    assert list(grad.state_dict()) == list(original["grad_model"])
    assert all(not p.requires_grad for model in (rec, grad) for p in model.parameters())
    del prefixed["rec_model"][next(iter(prefixed["rec_model"]))]
    torch.save(prefixed, path)
    with pytest.raises(RuntimeError):
        load_codebrain_models(path, config["codebrain_root"], config["architecture"], "cpu")


def test_patient_mean_uses_patients_not_case_counts():
    result = patient_mean(["p1", "p1", "p1", "p2"], [1., 1., 1., -1.], draws=10000, seed=2027)
    assert result == dict(mean=0.0, ci95=[-1.0, 1.0], n_patients=2, n_rows=4)
