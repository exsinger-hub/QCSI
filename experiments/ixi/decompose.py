"""Harm/information summaries matching results/lso_decomposition/ixi_decomposition.json."""

from collections import defaultdict
import time
from .common import rows, save, append, now
from .config import output_path, parse_config
from . import cluster_stats as st

METRICS = ["ssim_brain", "psnr_brain", "ssim_whole", "psnr_whole"]
DELTA = 0.002


def effect(base, clean, keep, drop, evidence=None, oracle=None):
    d = {**base, "metrics": {}, "evidence": evidence}
    for m in METRICS:
        if m not in clean or m not in keep or m not in drop:
            continue
        h = float(clean[m] - keep[m])
        v = float(clean[m] - drop[m])
        u = float(drop[m] - keep[m])
        d["metrics"][m] = {
            "H": h,
            "V": v,
            "U": u,
            "H_gt_V": float(h > v),
            "headroom_only_repair_can_reach": h - max(u, 0.0),
            "identity_abs_error": abs(u - (h - v)),
        }
        if oracle is not None:
            d["metrics"][m]["repair_minus_any_single_deletion_oracle"] = h - oracle[m]
    return d


def summarize(rr):
    ids = [r["subject_id"] for r in rr]
    out = {"n_patients": len(set(ids)), "n_rows": len(rr), "metrics": {}}
    for m in rr[0]["metrics"]:
        out["metrics"][m] = {
            k: st.mean(ids, [r["metrics"][m][k] for r in rr])
            for k in rr[0]["metrics"][m]
            if k != "identity_abs_error"
        }
        out["metrics"][m]["identity_max_abs_error"] = max(
            r["metrics"][m]["identity_abs_error"] for r in rr
        )
        if all(r["evidence"] is not None for r in rr):
            out["metrics"][m]["spearman"] = {
                e: {
                    k: st.rho(ids, [r["evidence"][e] for r in rr], [r["metrics"][m][k] for r in rr])
                    for k in ("H", "V", "U")
                }
                for e in ("unary", "relational")
            }
    m = "ssim_brain"
    y = [r["metrics"][m]["U"] > DELTA for r in rr]
    scores = {
        "H": [r["metrics"][m]["H"] for r in rr],
        "minus_V": [-r["metrics"][m]["V"] for r in rr],
        "V_raw": [r["metrics"][m]["V"] for r in rr],
    }
    if all(r["evidence"] is not None for r in rr):
        scores.update({e: [r["evidence"][e] for r in rr] for e in ("unary", "relational")})
    out["benefit_auc"] = {k: st.auc(ids, y, s) for k, s in scores.items()}
    return out


def collect(evaluation):
    out, nraw, naturaln = [], 0, 0
    for path in sorted(evaluation.glob("IXI*.jsonl")):
        records = list(rows(path))
        nraw += len(records)
        clean, paired = {}, defaultdict(list)
        for row in records:
            key = (row["subject"], row["slice_index"], row["axial_index"], row["target"])
            if row["family"] == "natural":
                if key in clean and clean[key] != row["keep"]:
                    raise ValueError("Inconsistent natural keep-all outputs")
                clean[key] = row["keep"]
                naturaln += 1
            paired[row["case_id"]].append(row)
        for row in records:
            if not row["injected"]:
                continue
            key = (row["subject"], row["slice_index"], row["axial_index"], row["target"])
            if key not in clean or len(paired[row["case_id"]]) != 2:
                raise ValueError("Missing clean reference or paired deletion")
            oracle = {
                metric: max(
                    0.0,
                    max(r["remove"][metric] - r["keep"][metric] for r in paired[row["case_id"]]),
                )
                for metric in METRICS
            }
            out.append(
                effect(
                    {
                        "case_id": row["case_id"],
                        "subject_id": row["subject"],
                        "family": row["family"],
                        "severity": row["severity"],
                        "target": row["target"],
                        "source": row["source"],
                    },
                    clean[key],
                    row["keep"],
                    row["remove"],
                    {name: row[name] for name in ("unary", "relational")},
                    oracle,
                )
            )
    if not out:
        raise ValueError("No designated synthetic source rows")
    counts = {
        "raw_source_rows": nraw,
        "synthetic_designated_rows": len(out),
        "natural_source_rows": naturaln,
        "missing_clean_pairs": 0,
        "missing_cases": 0,
        "natural_keep_all_stored_per_slice": True,
        "recomputed_clean": False,
    }
    return out, counts


def run(cfg):
    global DELTA
    st.configure(cfg)
    DELTA = cfg["statistics"]["delta"]
    start = time.monotonic()
    records, counts = collect(output_path(cfg, "evaluation"))
    out = output_path(cfg, "analysis")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ixi_decomposition_rows.jsonl"
    path.write_text("", encoding="utf-8")
    for row in records:
        append(path, row)
    result = {
        "status": "COMPLETE",
        "model": "ixi",
        "bootstrap": {
            "unit": "patient",
            "draws": st.BOOT,
            "seed": st.SEED,
            "interval": "percentile95",
            "patient_mean_estimand": True,
        },
        "benefit_event": f"brain SSIM U > {DELTA:g}",
        "correlation_estimand": "case-level; all repeated slices/seeds retained",
        "counts": counts,
        "sources_sha256": {},
        "derived_rows_sha256": "",
        "identity_max_abs_error": max(
            x["identity_abs_error"] for row in records for x in row["metrics"].values()
        ),
        "groups": {},
        "statistics_self_test": st.self_test(),
    }
    groups = {"overall": records}
    groups.update(
        {
            family: [r for r in records if r["family"] == family]
            for family in sorted({r["family"] for r in records})
        }
    )
    for name, selected in groups.items():
        result["groups"][name] = summarize(selected)
    result["severity"] = {}
    for family, severity in sorted({(r["family"], r["severity"]) for r in records}):
        selected = [r for r in records if r["family"] == family and r["severity"] == severity]
        ids = [r["subject_id"] for r in selected]
        result["severity"][f"{family}_{severity}"] = {
            metric: {
                quantity: st.mean(ids, [r["metrics"][metric][quantity] for r in selected])
                for quantity in ("H", "V", "U")
            }
            for metric in selected[0]["metrics"]
        }
    result.update(elapsed_seconds=time.monotonic() - start, updated_utc=now(), completed_utc=now())
    save(out / "ixi_decomposition.json", result)
    return result


def main(argv=None):
    cfg, _ = parse_config(__doc__, argv)
    run(cfg)


if __name__ == "__main__":
    main()
