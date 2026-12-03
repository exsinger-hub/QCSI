"""Keep-all, label-informed deletion, zero-fill, and nonempty subset lattice.

Produces inputs for ``results/codebrain/endpoints.json``,
``results/cohort224/codebrain/new224.json``, and
``results/lso_decomposition/codebrain_decomposition.json``.
"""
from __future__ import annotations

from contextlib import ExitStack
import itertools
import time

import numpy as np

from .adapter import CodeBrainAdapter, build_prior_volume
from .calibrate import evidence
from .cases import SliceDataset
from .config import artifact, evaluation_cases, load_config, read_json, row_writer
from .corruptions import GRIDS, corrupt_sources
from .metrics import legacy_metrics, local_metrics, metric


def cells(config):
    for family, severities in config["families"].items():
        for severity in severities:
            severity = float(severity)
            if family not in GRIDS or severity not in GRIDS[family]:
                raise ValueError(f"unsupported corruption cell {family}, {severity}")
            yield family, severity


def decomposition(row, clean, keep, drop):
    result = {key: row[key] for key in ("case_id", "subject_id", "family", "position", "severity", "k_inputs")}
    result.update(clean=clean, keep=keep, drop=drop, metrics={}, evidence=None)
    for name in clean:
        harm, value, utility = clean[name] - keep[name], clean[name] - drop[name], drop[name] - keep[name]
        result["metrics"][name] = dict(H=harm, V=value, U=utility, H_gt_V=float(harm > value),
                                       headroom_only_repair_can_reach=harm - max(utility, 0.0),
                                       identity_abs_error=abs(utility - (harm - value)))
    return result


def assert_zero_identity(sources, target, removed):
    zero = {s: np.zeros_like(image) if s == removed else image for s, image in sources.items()}
    dropped = {s: image for s, image in sources.items() if s != removed}
    zp, zm = build_prior_volume(zero, target)
    dp, dm = build_prior_volume(dropped, target)
    if not np.array_equal(zp, dp) or np.array_equal(zm, dm):
        raise AssertionError("zero-fill/removal input identity changed")
    return zero


def intervene(config, adapter=None):
    adapter = adapter or CodeBrainAdapter(config)
    dataset = SliceDataset(config)
    calibration = read_json(artifact(config, "calibration"))
    references = evaluation_cases(config)
    grid = list(cells(config))
    started = time.monotonic()
    count = 0
    with ExitStack() as stack:
        write = stack.enter_context(row_writer(artifact(config, "interventions")))
        write_clean = stack.enter_context(row_writer(artifact(config, "clean")))
        write_decomposition = stack.enter_context(row_writer(artifact(config, "decomposition")))
        for index, reference in enumerate(references):
            clean, truth, segmentation = dataset.case(reference)
            names, target = list(clean), reference["target_modality"]
            cache = {}
            for size in range(1, len(names) + 1):
                for subset in itertools.combinations(names, size):
                    cache[subset] = adapter.predict({s: clean[s] for s in subset}, target)
            clean_quality = metric(cache[tuple(names)], truth)
            clean_evidence = evidence(clean, {s: cache[(s,)] for s in names}, target, calibration)
            write_clean(dict(case_id=reference["case_id"], subject_id=reference["subject_id"],
                             clean=legacy_metrics(clean_quality)))
            for position in config["positions"]:
                designated = names[position]
                drop_prediction = cache[tuple(s for s in names if s != designated)]
                drop_quality = metric(drop_prediction, truth)
                for family, severity in grid:
                    observed, intervention = corrupt_sources(clean, reference["case_id"], family, severity, position)
                    prediction = adapter.predict(observed, target)
                    keep_quality = metric(prediction, truth)
                    zero = assert_zero_identity(observed, target, designated)
                    if index == 0 and severity == 1.0:
                        if not np.array_equal(adapter.predict(zero, target), drop_prediction):
                            raise AssertionError("separate zero-fill and removal predictions differ")
                    keep, drop = legacy_metrics(keep_quality), legacy_metrics(drop_quality)
                    row = {key: reference[key] for key in ("case_id", "subject_id", "slice_k", "target_modality", "k_inputs")}
                    row.update(family=family, position=position, severity=severity, sources=names,
                               designated_source=designated, keep=keep, drop=drop, zero=drop,
                               delta={m: drop[m] - keep[m] for m in keep},
                               zero_equals_removal=True, intervention=intervention, target_access=False)
                    if severity in config["lattice_severities"]:
                        predictions = {tuple(names): prediction}
                        for size in range(1, len(names)):
                            for subset in itertools.combinations(names, size):
                                predictions[subset] = (cache[subset] if designated not in subset else
                                                       adapter.predict({s: observed[s] for s in subset}, target))
                        row["lattice"] = {"+".join(subset): legacy_metrics(metric(p, truth))
                                          for subset, p in predictions.items()}
                        row["evidence"] = evidence(observed, {s: predictions[(s,)] for s in names}, target, calibration)
                        row["clean_evidence"] = clean_evidence
                        for source in names:
                            assert_zero_identity(observed, target, source)
                    if family == "noise" and severity == 1.0:
                        row.update(local_keep=local_metrics(prediction, truth, segmentation),
                                   local_drop=local_metrics(drop_prediction, truth, segmentation),
                                   lesion_pixels=int(np.count_nonzero(segmentation)))
                    write(row)
                    write_decomposition(decomposition(row, clean_quality, keep_quality, drop_quality))
                    count += 1
            if (index + 1) % 16 == 0:
                print(f"Interventions: {index + 1}/{len(references)} cases", flush=True)
    print(f"Wrote {count} intervention rows in {time.monotonic() - started:.1f}s.")


def main(argv=None):
    intervene(load_config(argv, __doc__))


if __name__ == "__main__":
    main()
