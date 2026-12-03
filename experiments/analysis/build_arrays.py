"""Per-case JSONL -> the array file read by ``python -m reproduce.lso_policies``.

    python -m experiments.analysis.build_arrays --input mria_cases.jsonl --out arrays/mria_arrays.npz
    python -m reproduce.lso_policies --data arrays --model mria

Keeps the singly corrupted cases with K = 3 sources (and, when the rows carry a position, the corruption at
input position 0) and writes the layout documented in ``data/percase/README.md``. Running it on the per-case
outputs of ``experiments/mria`` and ``experiments/codebrain`` gives ``data/percase/{mria,codebrain}_arrays.npz``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lso.policy import patient_folds

ROLES = ("t1c", "t1n", "t2f", "t2w")


def _metric(bundle, name="ssim_brain"):
    if isinstance(bundle, dict):
        return float(bundle.get(name, bundle.get({"ssim_brain": "masked_ssim", "ssim_whole": "ssim"}[name], np.nan)))
    return float(bundle)


def build(rows):
    keep = [r for r in rows if len(r["sources"]) == 3 and r.get("position", 0) in (0, None)]
    n = len(keep)
    out = {k: [] for k in ("patient", "family", "severity", "target", "source", "designated", "utility", "lso",
                           "effects", "effects_whole", "features", "key")}
    for r in keep:
        src = sorted(r["sources"])
        target = r.get("target") or r.get("target_modality") or next(t for t in ROLES if t not in src)
        out["patient"].append(r["subject_id"])
        out["family"].append(r["family"])
        out["severity"].append(float(r["severity"]))
        out["target"].append(target)
        out["source"].append(src)
        out["designated"].append([s == r["designated_source"] for s in src])
        out["utility"].append([_metric(r["utility"][s]) for s in src])
        out["lso"].append([_metric(r["lso"][s]) for s in src])
        for key, metric in (("effects", "ssim_brain"), ("effects_whole", "ssim_whole")):
            eff = np.full((3, len(ROLES)), np.nan)
            for i, s in enumerate(src):
                for j, t in enumerate(ROLES):
                    if t in r["pseudo_effects"].get(s, {}):
                        eff[i, j] = _metric(r["pseudo_effects"][s][t], metric)
            out[key].append(eff)
        out["features"].append([[float(r["evidence"][s]["unary"]), float(r["evidence"][s]["relational"])] for s in src])
        out["key"].append(json.dumps([r.get("seed"), r["case_id"], r["family"], r["severity"]], separators=(",", ":")))
    text = {"patient", "family", "target", "source", "key"}
    arrays = {k: np.asarray(v, dtype=str if k in text else None) for k, v in out.items()}
    folds = patient_folds(sorted(set(arrays["patient"])))
    arrays["fold"] = np.array([folds[p] for p in arrays["patient"]])
    assert len(arrays["patient"]) == n
    return arrays


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, nargs="+", required=True, help="per-case JSONL file(s), e.g. one per seed")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for path in args.input for line in path.open(encoding="utf-8") if line.strip()]
    arrays = build(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(f"{len(arrays['patient'])} cases -> {args.out}")


if __name__ == "__main__":
    main()
