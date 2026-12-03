"""Import a user-supplied CodeBrain implementation; no model code is bundled.

Implements the target-hidden two-stage inference used for
``results/codebrain/endpoints.json``. Model state_dict names are untouched.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

from .config import sha256

MODALITIES = ("t1n", "t1c", "t2w", "t2f")
CHANNELS = ("flair", "t1", "t2", "t1ce")
CHANNEL_INDEX = {"t2f": 0, "t1n": 1, "t2w": 2, "t1c": 3}


def configure_determinism(seed=20260726, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def build_prior_volume(sources, target_modality):
    if target_modality not in MODALITIES or target_modality in sources:
        raise ValueError("target must be a known modality absent from sources")
    if not sources or not set(sources).issubset(MODALITIES):
        raise ValueError("at least one known source modality is required")
    arrays = {name: np.asarray(array, dtype=np.float32) for name, array in sources.items()}
    if any(a.ndim != 2 or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("source arrays must be finite 2-D images")
    if len({a.shape for a in arrays.values()}) != 1:
        raise ValueError("source shapes differ")
    height, width = next(iter(arrays.values())).shape
    prior = np.zeros((1, 4, height, width), dtype=np.float32)
    membership = np.zeros(4, dtype=np.uint8)
    for name, array in arrays.items():
        prior[0, CHANNEL_INDEX[name]] = array
        membership[CHANNEL_INDEX[name]] = 1
    return prior, membership


def _import_codebrain_classes(codebrain_root):
    root = Path(codebrain_root).resolve()
    implementation = root / "lib" / "codebrain.py"
    if not implementation.is_file():
        raise FileNotFoundError(f"expected CodeBrain implementation at {implementation}")
    sys.path.insert(0, str(root))
    try:
        importlib.invalidate_caches()
        module = importlib.import_module("lib.codebrain")
        if Path(module.__file__).resolve() != implementation:
            raise ImportError("another lib.codebrain is already imported; use a fresh process")
        return module.CodeBrain, module.CodeBrain_Grader
    finally:
        sys.path.remove(str(root))


def _normalise_state_dict(state):
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint state_dict must be a nonempty mapping")
    if all(name.startswith("module.") for name in state):
        return {name[len("module."):]: value for name, value in state.items()}
    return state


def load_codebrain_models(checkpoint, codebrain_root, architecture, device):
    reconstruction_class, grader_class = _import_codebrain_classes(codebrain_root)
    args = SimpleNamespace(**architecture)
    options = SimpleNamespace(INPUT_C=4, OUTPUT_C=4)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not {"rec_model", "grad_model"}.issubset(state):
        raise ValueError("checkpoint must contain rec_model and grad_model")
    reconstruction = reconstruction_class(args, options)
    grader = grader_class(args, options)
    reconstruction.load_state_dict(_normalise_state_dict(state["rec_model"]), strict=True)
    grader.load_state_dict(_normalise_state_dict(state["grad_model"]), strict=True)
    for model in (reconstruction, grader):
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return reconstruction, grader


class CodeBrainAdapter:
    """Frozen FP32 generator accepting an ordered modality-to-image mapping."""

    def __init__(self, config):
        configure_determinism(int(config["seed"]), int(config["threads"]))
        expected = config.get("checkpoint_sha256")
        if expected and sha256(config["checkpoint"]) != expected:
            raise ValueError("checkpoint SHA-256 differs from the configured checkpoint")
        self.device = torch.device(config["device"])
        self.rec_model, self.grad_model = load_codebrain_models(
            config["checkpoint"], config["codebrain_root"], config["architecture"], self.device
        )
        self.forwards = 0

    def predict(self, sources, target):
        prior, _ = build_prior_volume(sources, target)
        tensor = torch.from_numpy(prior).to(device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            levels = self.grad_model(tensor)
            if len(levels) != len(self.grad_model.fsq_levels):
                raise ValueError("grader outputs do not match its FSQ levels")
            codes = []
            for logits, count in zip(levels, self.grad_model.fsq_levels):
                count = int(count)
                if count <= 1:
                    raise ValueError("FSQ levels must exceed one")
                index = (torch.sigmoid(logits) > 0.5).sum(dim=1)
                # Even levels use n, odd levels use n-1, as in the frozen evaluator.
                denominator = count if count % 2 == 0 else count - 1
                codes.append(index / denominator * 2.0 - 1.0)
            encoded = self.rec_model.prior_encoder(tensor)
            prediction = self.rec_model.decoder(torch.stack(codes, dim=1), encoded)
            if prediction.ndim != 4 or tuple(prediction.shape[:2]) != (1, 4):
                raise ValueError("CodeBrain must return shape (1, 4, H, W)")
            self.forwards += 1
            return prediction[0, CHANNEL_INDEX[target]].clamp(0.0, 1.0).float().cpu().numpy()
