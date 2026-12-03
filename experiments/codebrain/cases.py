"""BraTS slice loading and the published eight-case-per-patient selector."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np

MODALITIES = ("t1n", "t1c", "t2w", "t2f")
# Historical selection bytes are retained to preserve the published case IDs.
_PANEL_NAMESPACE = bytes.fromhex("716373692d726f757465722d6669742d76317c")


def canonical_subject(subject):
    return re.sub(r"-\d+$", "", subject)


def validate_cohorts(cohorts):
    groups = {}
    for name in ("train", "validation", "evaluation"):
        subjects = cohorts[name]
        canonical = {canonical_subject(subject) for subject in subjects}
        if not subjects or len(canonical) != len(subjects):
            raise ValueError(f"{name} is empty or contains duplicate patients/sessions")
        groups[name] = canonical
    for left, right in itertools.combinations(groups, 2):
        if groups[left] & groups[right]:
            raise ValueError(f"patient overlap between {left} and {right}")


def canonical_case_id(row):
    payload = {key: value for key, value in row.items() if key != "case_id"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def select_slice_roles(slices, tumor_areas, foreground_areas):
    ordered = sorted(set(map(int, slices)))
    if len(ordered) < 3:
        raise ValueError("at least three complete slices per patient are required")
    if any(tumor_areas.values()):
        maximum = min(ordered, key=lambda k: (-int(tumor_areas[k]), k))
        adjacent = min((k for k in ordered if k != maximum), key=lambda k: (abs(k - maximum), k))
        median = ordered[len(ordered) // 2]
        brain = min((k for k in ordered if k not in {maximum, adjacent}), key=lambda k: (abs(k - median), k))
        return {"tumor_max": maximum, "adjacent": adjacent, "brain_median": brain}
    ranked = sorted(ordered, key=lambda k: (int(foreground_areas[k]), k))
    chosen = []
    for quantile in (0.25, 0.5, 0.75):
        target = (len(ranked) - 1) * quantile
        index = min((i for i in range(len(ranked)) if i not in chosen), key=lambda i: (abs(i - target), i))
        chosen.append(index)
    return {role: ranked[index] for role, index in zip(("foreground_q25", "foreground_q50", "foreground_q75"), chosen)}


def clean_panel(subject, roles, lesion_eligible):
    candidates = defaultdict(list)
    for role, slice_k in roles.items():
        for target in MODALITIES:
            available = tuple(m for m in MODALITIES if m != target)
            for inputs in [available] + list(itertools.combinations(available, 2)):
                for designated in inputs:
                    row = dict(
                        # This historical field is part of the hash, not the patient's split.
                        partition="train", subject_id=subject, cohort=subject.split("-")[1],
                        lesion_eligible=bool(lesion_eligible), slice_role=role, slice_k=int(slice_k),
                        target_modality=target, input_modalities=list(inputs), k_inputs=len(inputs),
                        designated_source=designated, bad_sources=[], family="clean",
                        condition_role="clean", anomaly_params={},
                    )
                    row["case_id"] = canonical_case_id(row)
                    candidates[(target, len(inputs))].append(row)
    return [min(values, key=lambda row: hashlib.sha256(_PANEL_NAMESPACE + row["case_id"].encode()).hexdigest())
            for _, values in sorted(candidates.items())]


def standardize_slice(array, border=16, eps=1e-6):
    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("expected one finite 2-D slice")
    if float(value.min()) < -eps or float(value.max()) > 1.0 + eps:
        raise ValueError("prepared slices must already lie in [0,1]")
    if border < 1 or 2 * border >= min(value.shape):
        raise ValueError("border must leave a nonempty image interior")
    edges = np.concatenate((value[:border].reshape(-1), value[-border:].reshape(-1),
                            value[border:-border, :border].reshape(-1), value[border:-border, -border:].reshape(-1)))
    background = float(np.median(edges))
    dynamic_range = 1.0 - background
    if dynamic_range <= eps:
        if float(np.max(np.abs(value - background))) <= eps:
            return np.zeros_like(value)
        raise ValueError("border background leaves no positive dynamic range")
    return np.clip((value - background) / dynamic_range, 0.0, 1.0).astype(np.float32, copy=False)


class SliceDataset:
    """Read modality/split/subject_modality_slice_NNN.npy without rewriting it."""

    def __init__(self, config):
        self.root = Path(config["data_root"])
        self.split = config["data_split"]
        self.border = int(config["border"])
        self.image_size = tuple(config["image_size"])

    def path(self, subject, slice_k, modality):
        return self.root / modality / self.split / f"{subject}_{modality}_slice_{slice_k:03d}.npy"

    def load(self, subject, slice_k, modality, standardize=True):
        value = np.load(self.path(subject, slice_k, modality), allow_pickle=False)
        if modality != "seg":
            value = value.astype(np.float32)
        if value.ndim == 3:
            value = value.squeeze()
        if value.shape != self.image_size or not np.isfinite(value).all():
            raise ValueError(f"invalid {modality} slice for {subject}: expected {self.image_size}, got {value.shape}")
        if modality != "seg" and standardize:
            value = standardize_slice(value, self.border)
        return value

    def patient_slices(self, subject):
        pattern = re.compile(re.escape(subject) + r"_t1n_slice_(\d+)\.npy$")
        values = []
        for path in sorted((self.root / "t1n" / self.split).glob(f"{subject}_t1n_slice_*.npy")):
            match = pattern.fullmatch(path.name)
            if match:
                slice_k = int(match.group(1))
                if all(self.path(subject, slice_k, m).is_file() for m in MODALITIES):
                    if not self.path(subject, slice_k, "seg").is_file():
                        raise FileNotFoundError(self.path(subject, slice_k, "seg"))
                    values.append(slice_k)
        if len(values) < 3:
            raise ValueError(f"fewer than three complete prepared slices for {subject} under {self.root}")
        return sorted(values)

    def selection(self, subject):
        slices = self.patient_slices(subject)
        tumor = {k: int(np.count_nonzero(self.load(subject, k, "seg", False))) for k in slices}
        foreground = {k: int(np.count_nonzero(self.load(subject, k, "t1n", False) > 0)) for k in slices}
        return select_slice_roles(slices, tumor, foreground), any(tumor.values())

    def case(self, row):
        subject, slice_k = row["subject_id"], int(row["slice_k"])
        sources = {m: self.load(subject, slice_k, m) for m in row["input_modalities"]}
        target = self.load(subject, slice_k, row["target_modality"])
        segmentation = self.load(subject, slice_k, "seg", False)
        return sources, target, segmentation
