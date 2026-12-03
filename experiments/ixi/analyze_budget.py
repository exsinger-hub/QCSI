"""Match results/checkpoints_mixtures/IXI_{3000,74000}_{cells,latency}.json.

The paired endpoint summary matches results/checkpoints_mixtures/A2_ixi_paired.json.
"""

from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import rows, read, save, now
from .config import output_path, parse_config
from . import cluster_stats as st

METRICS = ["ssim_brain", "psnr_brain", "ssim_whole", "psnr_whole"]


def bootweights(patients, stratified=False):
    return st.weights(len(patients))


def summary(ids, values, stratified=False):
    ids = np.asarray(ids)
    a = np.asarray(values, dtype=float)
    patients, idx = np.unique(ids, return_inverse=True)
    assert len(patients) and np.isfinite(a).all()
    if a.ndim == 1:
        a = a[:, None]
    pv = np.column_stack([np.bincount(idx, weights=v) / np.bincount(idx) for v in a.T])
    distribution = bootweights(tuple(patients)) @ pv / len(patients)
    result = []
    for j in range(a.shape[1]):
        ci = np.quantile(distribution[:, j], [0.025, 0.975]).tolist()
        result.append(
            {
                "estimate": float(pv[:, j].mean()),
                "ci95": ci,
                "n_patients": len(patients),
                "n_rows": len(ids),
                "classification": (
                    "positive" if ci[0] > 0 else "negative" if ci[1] < 0 else "inconclusive"
                ),
            }
        )
    return result


def summarize_rows(rr):
    good = [r for r in rr if r.get("status", "COMPLETE") == "COMPLETE"]
    result = dict(
        n_rows=len(good),
        n_rows_original=len(rr),
        n_unreachable=len(rr) - len(good),
        n_patients=len({r["patient"] for r in good}),
        n_patients_original=len({r["patient"] for r in rr}),
    )
    if not good:
        return dict(**result, status="UNREACHABLE", classification="inconclusive")
    fields = [
        (quantity, m)
        for quantity in ("U", "H", "V", "keep", "clean", "drop")
        for m in METRICS
        if m in good[0][quantity]
    ]
    values = np.array([[r[q][m] for q, m in fields] for r in good])
    stats = summary([r["patient"] for r in good], values, stratified=False)
    for (q, m), v in zip(fields, stats):
        result.setdefault(q, {})[m] = v
    if "achieved_snr_db" in good[0]:
        result["achieved_snr_db"] = summary(
            [r["patient"] for r in good], [r["achieved_snr_db"] for r in good], stratified=False
        )[0]
    result.update(status="COMPLETE", classification=result["U"]["ssim_brain"]["classification"])
    return result


def cellkey(r):
    if "target_snr_db" in r:
        return f"snr={r['target_snr_db']:g}"
    if "sigma" in r:
        return f"sigma={r['sigma']:g}"
    return f"{r['family']}={r['severity']:g}"


def aggregate(path):
    rr = list(rows(path))
    groups = defaultdict(list)
    for r in rr:
        base = cellkey(r)
        pos = r.get("position", 0)
        groups[f"{base}|position={pos}|overall"].append(r)
        if r["model"] == "ixi":
            groups[f"{base}|position=pooled|overall"].append(r)
        if r.get("status") == "UNREACHABLE":
            continue
        groups[
            f'{base}|position={pos}|source={r["source"]}|target={r["target"]}|K={r["k"]}'
        ].append(r)
    result = dict(
        status="COMPLETE",
        utc=now(),
        raw_sha256="",
        raw=str(path),
        bootstrap=dict(
            draws=st.BOOT,
            seed=st.SEED,
            unit="patient",
            paired=True,
            strata="MEN/MET for BraTS; all for IXI",
        ),
        cells={k: summarize_rows(v) for k, v in groups.items()},
    )
    # Keep primary cells distinct from source-role/cardinality sensitivity cells.
    result["primary_cells"] = [k for k in result["cells"] if k.endswith("|overall")]
    return result


def paired(short, long):
    def key(r):
        return (r["case_id"], r.get("position", 0), cellkey(r))

    a = {key(r): r for r in rows(short) if r.get("status", "COMPLETE") == "COMPLETE"}
    b = {key(r): r for r in rows(long) if r.get("status", "COMPLETE") == "COMPLETE"}
    assert set(a) == set(b), (short, long, len(a), len(b))
    groups = defaultdict(list)
    for k, r in b.items():
        old = a[k]
        out = {x: r[x] for x in ("patient", "model", "source", "target", "k", "case_id")}
        out.update(
            {
                q: {m: r[q][m] - old[q][m] for m in old[q]}
                for q in ("U", "H", "V", "keep", "drop", "clean")
            }
        )
        groups[k[2]].append(out)
    return {k: summarize_rows(v) for k, v in groups.items()}


def latency(path):
    raw = read(path)
    rr = raw["samples"]
    groups = defaultdict(list)
    for r in rr:
        groups[f"{r['policy']}|K={r['k']}"].append(r)
    result = dict(
        status="COMPLETE",
        utc=now(),
        raw_sha256="",
        gpu=raw["gpu"],
        torch=raw["torch"],
        cuda=raw["cuda"],
        groups={},
        paired={},
    )
    for name, rs in groups.items():
        fields = [k for k in rs[0] if k.endswith("_ms")]
        ids = np.array([r["patient"] for r in rs])
        pp, pid = np.unique(ids, return_inverse=True)
        strata = False
        w = bootweights(tuple(pp), strata)
        means = summary(ids, [[r[f] for f in fields] for r in rs], stratified=strata)
        res = {}
        for k, v in zip(fields, means):
            pv = np.bincount(pid, weights=[r[k] for r in rs]) / np.bincount(pid)
            med = np.median(pv)
            draw = np.array([np.median(np.repeat(pv, z.astype(int))) for z in w])
            res[k] = dict(
                mean=v,
                median_patient_mean=dict(
                    estimate=float(med),
                    ci95=np.quantile(draw, [0.025, 0.975]).tolist(),
                    n_patients=len(pp),
                    n_rows=len(rs),
                ),
            )
        result["groups"][name] = dict(
            metrics=res,
            forwards=rs[0]["forwards"],
            precision=rs[0]["precision"],
            batch_size=1,
            repetitions_per_patient=len({r["repetition"] for r in rs}),
            warmup=rs[0]["warmup_repetitions"],
        )
    left, right = "relational|K=2", "keep_all|K=2"
    if left in groups and right in groups:
        ls = {(r["patient"], r["repetition"]): r for r in groups[left]}
        rs = {(r["patient"], r["repetition"]): r for r in groups[right]}
        assert set(ls) == set(rs)
        result["paired"]["relational_minus_keep_all|K=2"] = summary(
            [p[0] for p in ls],
            [ls[p]["device_forward_ms"] - rs[p]["device_forward_ms"] for p in ls],
            stratified=False,
        )[0]
    return result


def run(cfg):
    st.configure(cfg)
    directory = output_path(cfg, "budget")
    out = output_path(cfg, "analysis")
    out.mkdir(parents=True, exist_ok=True)
    endpoint = cfg["budget"]["endpoint"]
    path = directory / f"IXI_{endpoint}.jsonl"
    save(out / f"IXI_{endpoint}_cells.json", aggregate(path))
    timing = directory / f"IXI_{endpoint}_latency_raw.json"
    if timing.exists():
        save(out / f"IXI_{endpoint}_latency.json", latency(timing))
    short = Path(cfg["paths"]["short_budget"])
    long = Path(cfg["paths"]["long_budget"])
    if short.exists() and long.exists():
        save(
            out / "A2_ixi_paired.json",
            {
                "status": "COMPLETE",
                "utc": now(),
                "direction": "74000_minus_3000",
                "cells": paired(short, long),
            },
        )


def main(argv=None):
    cfg, _ = parse_config(__doc__, argv)
    run(cfg)


if __name__ == "__main__":
    main()
