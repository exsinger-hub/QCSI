"""Original clean joint-target schedule and development case construction."""
import hashlib
import itertools
import json
import numpy as np

def _stable_digest(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()

def canonical_target_case_id(row: dict) -> str:
    payload = {key: value for (key, value) in row.items() if key != 'case_id'}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return _stable_digest(encoded)

def _finish_case(row: dict) -> dict:
    finished = dict(row)
    finished['input_modalities'] = sorted(finished['input_modalities'])
    finished['target_modalities'] = sorted(finished['target_modalities'])
    finished['corruptions'] = sorted(finished.get('corruptions', []), key=lambda item: item['source'])
    finished['case_id'] = canonical_target_case_id(finished)
    return finished

def _target_schedule(n_cases: int) -> list[int]:
    if n_cases < 4 or n_cases % 4:
        raise ValueError('n_cases must be a positive multiple of four')
    return [1] * (n_cases // 4) + [2] * (n_cases // 2) + [3] * (n_cases // 4)

def build_train_target_cases(subject_slices: dict[str, list[int]], modalities, n_cases: int=12000, seed: int=17) -> list[dict]:
    if not subject_slices:
        raise ValueError('subject_slices cannot be empty')
    modalities = sorted(modalities)
    if len(modalities) != 4:
        raise ValueError('MRI-A requires four modalities')
    if any((not slices for slices in subject_slices.values())):
        raise ValueError('every subject must have at least one common slice')
    rng = np.random.default_rng(seed)
    schedule = _target_schedule(n_cases)
    rng.shuffle(schedule)
    subjects = sorted(subject_slices)
    target_combinations = {count: list(itertools.combinations(modalities, count)) for count in (1, 2, 3)}
    rows = []
    for (case_index, target_count) in enumerate(schedule):
        subject = subjects[case_index % len(subjects)]
        slices = sorted(subject_slices[subject])
        slice_k = int(slices[int(rng.integers(0, len(slices)))])
        combinations = target_combinations[target_count]
        targets = list(combinations[int(rng.integers(0, len(combinations)))])
        available_sources = [modality for modality in modalities if modality not in targets]
        source_count = 1 + case_index % len(available_sources)
        sources = rng.choice(available_sources, size=source_count, replace=False).tolist()
        rows.append(_finish_case({
            'partition': 'train_fit', 'case_seed': int(seed * 10000019 + case_index),
            'subject_id': subject, 'slice_k': slice_k, 'input_modalities': sources,
            'target_modalities': targets, 'scenario': 'clean', 'corruptions': [],
        }))
    return rows

def _dev_row(subject: str, slice_k: int, sources: list[str], targets: list[str], scenario: str) -> dict:
    key = f'jt-dev-v1|{subject}|{slice_k}|{sources}|{targets}|{scenario}'
    seed = int(_stable_digest(key)[:16], 16) % 2 ** 32
    corruptions = []
    return _finish_case({
        'partition': 'dev', 'case_seed': seed, 'subject_id': subject,
        'slice_k': int(slice_k), 'input_modalities': sources, 'target_modalities': targets,
        'scenario': scenario, 'corruptions': corruptions,
    })

def build_dev_target_cases(subject_slices: dict[str, list[int]], modalities) -> list[dict]:
    modalities = sorted(modalities)
    if len(modalities) != 4:
        raise ValueError('MRI-A requires four modalities')
    rows = []
    for subject in sorted(subject_slices):
        slices = sorted(subject_slices[subject])
        if not slices:
            raise ValueError(f'subject {subject} has no common slices')
        slice_k = int(slices[len(slices) // 2])
        for target_count in (1, 2, 3):
            for target_tuple in itertools.combinations(modalities, target_count):
                targets = list(target_tuple)
                complement = [modality for modality in modalities if modality not in targets]
                for source_count in range(1, len(complement) + 1):
                    for source_tuple in itertools.combinations(complement, source_count):
                        sources = list(source_tuple)
                        rows.append(_dev_row(subject, slice_k, sources, targets, 'clean'))
    return rows
