"""Target-free LSO and residual scores, with separate target-based outcomes.

Supplies ``results/lso_decomposition/codebrain_lso_evaluation.json``,
``results/checkpoints_mixtures/codebrain/A8_results.json``, and the clean/corrupt
mixture and signed-utility analyses. Policy fitting belongs to experiments/analysis.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import time

import numpy as np

from .adapter import CodeBrainAdapter
from .calibrate import evidence
from .cases import SliceDataset
from .config import artifact, evaluation_cases, load_config, read_json, row_writer
from .corruptions import corrupt_sources
from .intervene import cells
from .metrics import metric


def pseudo_scores(adapter, observed, variant="original"):
    """Accept observed inputs only: no hidden target, labels, or clean images.

The midpoint median is the mean of two effects for K=3. Empty-input
predictions are unsupported, so this estimator is undefined for K=2.
"""
    names = list(observed)
    if len(names) != 3:
        raise ValueError("LSO requires exactly three observed sources")
    effects = {i: {} for i in names}
    single = {i: {} for i in names}
    keep = {}
    for pseudo in names:
        rest = [i for i in names if i != pseudo]
        keep[pseudo] = metric(adapter.predict({i: observed[i] for i in rest}, pseudo), observed[pseudo], variant)
        for candidate in rest:
            remaining = {i: observed[i] for i in rest if i != candidate}
            removed = metric(adapter.predict(remaining, pseudo), observed[pseudo], variant)
            single[candidate][pseudo] = removed
            effects[candidate][pseudo] = {m: removed[m] - keep[pseudo][m] for m in removed}
    lso = {i: {m: float(np.median([value[m] for value in effects[i].values()]))
               for m in keep[names[0]]} for i in names}
    own = {i: 1.0 - keep[i]["ssim_brain"] for i in names}
    others = {i: float(np.median([own[j] for j in names if j != i])) for i in names}
    return dict(lso=lso, pseudo_effects=effects, pseudo_keep=keep, pseudo_single=single,
                residual_self=own, residual_others=others,
                target_access_for_estimator=False, pseudo_mask="observed pseudo-target > 0",
                scoring_forwards=9)


def target_outcomes(adapter, observed, target, truth, calibration, variant="original"):
    keep = metric(adapter.predict(observed, target), truth, variant)
    utility, singleton_predictions = {}, {}
    for candidate in observed:
        dropped = {s: value for s, value in observed.items() if s != candidate}
        quality = metric(adapter.predict(dropped, target), truth, variant)
        utility[candidate] = {name: quality[name] - keep[name] for name in keep}
        singleton_predictions[candidate] = adapter.predict({candidate: observed[candidate]}, target)
    return dict(keep=keep, utility=utility,
                evidence=evidence(observed, singleton_predictions, target, calibration))


def clean_key(reference):
    spec = [reference["subject_id"], reference["slice_k"], reference["target_modality"], reference["input_modalities"]]
    return hashlib.sha256(json.dumps(spec, separators=(",", ":")).encode()).hexdigest()


def source_rows(row, clean):
    """One record per candidate; clean/corrupt pairing is for analysis only."""
    for candidate in row["sources"]:
        yield dict(case_id=row["case_id"], subject_id=row["subject_id"], slice_k=row["slice_k"],
                   target=row["target"], family=row["family"], severity=row["severity"],
                   position=row["position"], source=candidate, sources=row["sources"],
                   corrupted=candidate == row["designated_source"],
                   lso=row["lso"][candidate], utility=row["utility"][candidate],
                   evidence=row["evidence"][candidate], keep=row["keep"],
                   residual_self=row["residual_self"][candidate], residual_others=row["residual_others"][candidate],
                   clean_key=clean["clean_key"], clean_lso=clean["lso"][candidate],
                   clean_utility=clean["utility"][candidate], clean_keep=clean["keep"],
                   clean_evidence=clean["evidence"][candidate],
                   clean_residual_self=clean["residual_self"][candidate],
                   clean_residual_others=clean["residual_others"][candidate])


def lso_forwards(config, adapter=None):
    adapter = adapter or CodeBrainAdapter(config)
    dataset = SliceDataset(config)
    calibration = read_json(artifact(config, "calibration"))
    references = [row for row in evaluation_cases(config) if row["k_inputs"] == 3]
    if not references:
        raise ValueError("the selected evaluation panel contains no K=3 cases")
    started, count = time.monotonic(), 0
    with ExitStack() as stack:
        writers = {position: stack.enter_context(row_writer(artifact(config, f"lso_position{position}")))
                   for position in config["positions"]}
        write_clean = stack.enter_context(row_writer(artifact(config, "clean_lso")))
        write_sources = stack.enter_context(row_writer(artifact(config, "source_rows")))
        for index, reference in enumerate(references):
            observed_clean, truth, _ = dataset.case(reference)
            target, names = reference["target_modality"], reference["input_modalities"]
            clean = dict(case_id=reference["case_id"], representative_case_id=reference["case_id"],
                         clean_key=clean_key(reference), subject_id=reference["subject_id"],
                         slice_k=reference["slice_k"], target=target, sources=names, seed=None,
                         **pseudo_scores(adapter, observed_clean),
                         **target_outcomes(adapter, observed_clean, target, truth, calibration))
            write_clean(clean)
            for position in config["positions"]:
                variant = "position1" if position == 1 else "original"
                for family, severity in cells(config):
                    observed, _ = corrupt_sources(observed_clean, reference["case_id"], family, severity, position)
                    scores = pseudo_scores(adapter, observed, variant)
                    outcomes = target_outcomes(adapter, observed, target, truth, calibration, variant)
                    row = dict(case_id=reference["case_id"], subject_id=reference["subject_id"],
                               slice_k=reference["slice_k"], target=target, position=position,
                               designated_source=names[position], sources=names, family=family, severity=severity,
                               evaluator_forwards=4, evidence_forwards=3, **scores, **outcomes)
                    writers[position](row)
                    for candidate in source_rows(row, clean):
                        write_sources(candidate)
                    count += 1
            if (index + 1) % 8 == 0:
                print(f"LSO: {index + 1}/{len(references)} cases", flush=True)
    print(f"Wrote {count} LSO rows in {time.monotonic() - started:.1f}s.")


def main(argv=None):
    lso_forwards(load_config(argv, __doc__))


if __name__ == "__main__":
    main()
