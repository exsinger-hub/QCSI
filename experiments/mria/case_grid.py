"""Deterministic slice roles, corruption positions, and same-cohort swap donors."""
import hashlib
import itertools
import json
from typing import Sequence
import numpy as np
from .slices import SliceIndex, load_slice

MODALITIES = ("t1n", "t1c", "t2w", "t2f")
SLICE_ROLES = ("tumor_max", "adjacent", "brain_median")
HIDDEN_ANOMALIES = ("misregistration", "subject_swap")
VISIBLE_CONTROLS = ("noise", "motion", "bias", "regional_dropout")

def stable_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()

def select_slice_roles(slices: Sequence[int], tumor_areas: dict[int, int | float]) -> dict[str, int]:
    ordered = sorted(set((int(value) for value in slices)))
    if len(ordered) < 3:
        raise ValueError('at least three distinct slices are required')
    missing = [value for value in ordered if value not in tumor_areas]
    if missing:
        raise ValueError(f'tumor areas missing for slices {missing}')
    tumor_max = min(ordered, key=lambda value: (-float(tumor_areas[value]), value))
    remaining = [value for value in ordered if value != tumor_max]
    adjacent = min(remaining, key=lambda value: (abs(value - tumor_max), value))
    remaining = [value for value in remaining if value != adjacent]
    median_reference = ordered[len(ordered) // 2]
    brain_median = min(remaining, key=lambda value: (abs(value - median_reference), value))
    return {'tumor_max': tumor_max, 'adjacent': adjacent, 'brain_median': brain_median}

def _cohort(subject_id: str) -> str:
    for cohort in ('MEN', 'MET'):
        if f'-{cohort}-' in subject_id:
            return cohort
    raise ValueError(f'cannot infer MEN/MET cohort from {subject_id!r}')

def match_swap_donor(
    *, recipient: str, recipient_features: Sequence[float],
    candidates: Sequence[dict], salt: str,
) -> dict:
    cohort = _cohort(recipient)
    reference = np.asarray(recipient_features, dtype=np.float64)
    eligible = []
    for candidate in candidates:
        subject_id = str(candidate['subject_id'])
        if subject_id == recipient or _cohort(subject_id) != cohort:
            continue
        features = np.asarray(candidate['features'], dtype=np.float64)
        if features.shape != reference.shape:
            raise ValueError('donor and recipient feature shapes must match')
        if not np.isfinite(features).all():
            raise ValueError('donor features must be finite')
        distance = float(np.linalg.norm(features - reference))
        tie = stable_digest([salt, subject_id, int(candidate['slice_k']), features.tolist()])
        eligible.append((distance, tie, subject_id, int(candidate['slice_k']), candidate))
    if not eligible:
        raise ValueError(f'no eligible same-cohort donor for {recipient}')
    return dict(min(eligible, key=lambda value: value[:4])[-1])

def canonical_case_id(row: dict) -> str:
    return stable_digest({key: value for (key, value) in row.items() if key != 'case_id'})

def build_case_grid(
    *, subject_slices: dict[str, Sequence[int]], modalities: Sequence[str],
    slice_roles: dict[str, dict[str, int]], anomalies: Sequence[str] = HIDDEN_ANOMALIES,
) -> list[dict]:
    modalities = tuple(modalities)
    if tuple(modalities) != MODALITIES:
        raise ValueError(f'modalities must be exactly {MODALITIES!r}')
    if not anomalies:
        raise ValueError('at least one anomaly is required')
    rows: list[dict] = []
    for subject_id in sorted(subject_slices):
        available_slices = {int(value) for value in subject_slices[subject_id]}
        roles = slice_roles.get(subject_id)
        if roles is None or set(roles) != set(SLICE_ROLES):
            raise ValueError(f'slice roles missing or invalid for {subject_id}')
        for slice_role in SLICE_ROLES:
            slice_k = int(roles[slice_role])
            if slice_k not in available_slices:
                raise ValueError(f'selected slice {slice_k} absent for subject {subject_id}')
            for target_modality in modalities:
                sources = [value for value in modalities if value != target_modality]
                source_sets = list(itertools.combinations(sources, 2)) + [tuple(sources)]
                for input_modalities in source_sets:
                    for designated_source in input_modalities:
                        for anomaly_family in anomalies:
                            row = {
                                'subject_id': subject_id, 'cohort': _cohort(subject_id),
                                'slice_k': slice_k, 'slice_role': slice_role,
                                'target_modality': target_modality,
                                'input_modalities': list(input_modalities),
                                'designated_source': designated_source,
                                'k_inputs': len(input_modalities),
                                'anomaly_family': str(anomaly_family), 'analysis_role': 'core',
                            }
                            if anomaly_family == 'misregistration':
                                parameter_seed = int(stable_digest(row)[:16], 16)
                                magnitude = (3, 6)[parameter_seed & 1]
                                row['anomaly_params'] = {
                                    'shift_y': magnitude if parameter_seed & 2 else -magnitude,
                                    'shift_x': magnitude if parameter_seed & 4 else -magnitude,
                                    'angle': 2.0 if parameter_seed & 8 else -2.0,
                                }
                            else:
                                row['anomaly_params'] = {}
                            row['case_id'] = canonical_case_id(row)
                            rows.append(row)
    validate_case_grid(rows, modalities=modalities)
    return rows

def build_visible_control_grid(
    *, subject_slices: dict[str, Sequence[int]], modalities: Sequence[str],
    slice_roles: dict[str, dict[str, int]], families: Sequence[str] = VISIBLE_CONTROLS,
    image_size: int = 256, dropout_side: int = 64,
) -> list[dict]:
    modalities = tuple(modalities)
    if tuple(modalities) != MODALITIES:
        raise ValueError(f'modalities must be exactly {MODALITIES!r}')
    unknown = set(families) - set(VISIBLE_CONTROLS)
    if unknown:
        raise ValueError(f'unknown visible controls: {sorted(unknown)}')
    rows: list[dict] = []
    for subject_id in sorted(subject_slices):
        roles = slice_roles.get(subject_id)
        if roles is None or 'tumor_max' not in roles:
            raise ValueError(f'tumor_max slice missing for {subject_id}')
        slice_k = int(roles['tumor_max'])
        if slice_k not in {int(value) for value in subject_slices[subject_id]}:
            raise ValueError(f'selected slice absent for {subject_id}')
        for target_modality in modalities:
            inputs = [value for value in modalities if value != target_modality]
            for designated_source in inputs:
                for family in families:
                    row = {
                        'subject_id': subject_id, 'cohort': _cohort(subject_id),
                        'slice_k': slice_k, 'slice_role': 'tumor_max',
                        'target_modality': target_modality, 'input_modalities': inputs,
                        'designated_source': designated_source, 'k_inputs': 3,
                        'control_family': str(family), 'analysis_role': 'continuity',
                    }
                    control_seed = int(stable_digest(row)[:8], 16)
                    row['control_seed'] = control_seed
                    if family == 'regional_dropout':
                        height = width = image_size
                        side = dropout_side
                        y0 = int(control_seed % (height - side + 1))
                        x0 = int(control_seed // 193 % (width - side + 1))
                        row['control_params'] = {'y0': y0, 'y1': y0 + side, 'x0': x0, 'x1': x0 + side}
                    else:
                        row['control_params'] = {'severity': 1.0}
                    row['case_id'] = canonical_case_id(row)
                    rows.append(row)
    case_ids = [row['case_id'] for row in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError('visible control case IDs are not unique')
    return rows

def validate_case_grid(rows: Sequence[dict], *, modalities: Sequence[str]) -> None:
    modality_set = set(modalities)
    seen: set[str] = set()
    for row in rows:
        case_id = str(row.get('case_id', ''))
        if not case_id or case_id in seen:
            raise ValueError(f'duplicate or empty case_id {case_id!r}')
        seen.add(case_id)
        if case_id != canonical_case_id(row):
            raise ValueError(f'case_id hash mismatch for {case_id}')
        inputs = list(row.get('input_modalities', []))
        if len(inputs) != int(row.get('k_inputs', -1)) or len(set(inputs)) != len(inputs):
            raise ValueError(f'invalid input set for {case_id}')
        if not set(inputs).issubset(modality_set):
            raise ValueError(f'unknown input modality for {case_id}')
        if row.get('target_modality') in inputs:
            raise ValueError(f'target modality appears in inputs for {case_id}')
        if row.get('target_modality') not in modality_set:
            raise ValueError(f'unknown target modality for {case_id}')
        if row.get('designated_source') not in inputs:
            raise ValueError(f'designated source missing from inputs for {case_id}')
        if int(row['k_inputs']) not in (2, 3):
            raise ValueError(f'K must be 2 or 3 for {case_id}')
        if row.get('slice_role') not in SLICE_ROLES:
            raise ValueError(f'invalid slice role for {case_id}')
        if row.get('analysis_role') != 'core':
            raise ValueError(f'core grid row has invalid analysis_role for {case_id}')
def _relative_position(slice_k: int, slices: list[int]) -> float:
    if not slices:
        raise ValueError('slice list cannot be empty')
    if len(slices) == 1 or slices[-1] == slices[0]:
        return 0.5
    return float((slice_k - slices[0]) / (slices[-1] - slices[0]))

def _image_features(array: np.ndarray, relative_position: float) -> list[float]:
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError('donor matching expects a finite 2-D image')
    foreground = array > 0
    values = array[foreground]
    if values.size == 0:
        mean = std = 0.0
    else:
        (mean, std) = (float(values.mean()), float(values.std()))
    return [float(relative_position), float(foreground.mean()), mean, std]

def _attach_swap_donors(
    rows: list[dict], *, index: SliceIndex, subject_slices: dict[str, list[int]],
    calibration: list[str], salt: str,
) -> tuple[list[dict], dict[str, dict]]:
    descriptor_cache: dict[tuple[str, int, str], list[float]] = {}

    def descriptor(subject: str, slice_k: int, modality: str) -> list[float]:
        key = (subject, int(slice_k), modality)
        if key not in descriptor_cache:
            array = load_slice(index.index[subject, int(slice_k)][modality])
            descriptor_cache[key] = _image_features(array, _relative_position(int(slice_k), subject_slices[subject]))
        return descriptor_cache[key]
    donor_map: dict[str, dict] = {}
    output: list[dict] = []
    for raw in rows:
        row = dict(raw)
        if row['anomaly_family'] == 'subject_swap':
            recipient = row['subject_id']
            modality = row['designated_source']
            recipient_slice = int(row['slice_k'])
            relative = _relative_position(recipient_slice, subject_slices[recipient])
            candidates = []
            recipient_cohort = row['cohort']
            for donor_subject in calibration:
                if f'-{recipient_cohort}-' not in donor_subject:
                    continue
                donor_slices = subject_slices.get(donor_subject, [])
                if not donor_slices:
                    continue
                donor_slice = min(donor_slices, key=lambda value: (abs(_relative_position(value, donor_slices) - relative), value))
                if modality not in index.index[donor_subject, donor_slice]:
                    continue
                candidates.append({'subject_id': donor_subject, 'slice_k': donor_slice, 'features': descriptor(donor_subject, donor_slice, modality)})
            donor = match_swap_donor(
                recipient=recipient,
                recipient_features=descriptor(recipient, recipient_slice, modality),
                candidates=candidates, salt=f"{salt}|{row['case_id']}",
            )
            row.update({
                'donor_subject_id': donor['subject_id'],
                'donor_slice_k': int(donor['slice_k']),
                'donor_modality': modality, 'donor_features': donor['features'],
            })
            row['case_id'] = canonical_case_id(row)
            donor_map[row['case_id']] = {key: row[key] for key in ('donor_subject_id', 'donor_slice_k', 'donor_modality', 'donor_features')}
        output.append(row)
    return (output, donor_map)
