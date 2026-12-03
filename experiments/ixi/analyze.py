"""Summaries matching results/ixi/{interventions,detection,natural_quality}.json.

Also writes natural_site_comparisons.json, designated_source_interventions.json,
and natural/ and synthetic/{benefit_cv,all_source_interventions}.json.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .common import rows, save
from .config import output_path, parse_config
from . import statistics as st
from .statistics import grouped_mean, spearman_ci, auc_boot, paired_auc

DELTA = 0.002


def read_frame(outdir):
    records = []
    for path in sorted(outdir.glob("IXI*.jsonl")):
        for row in rows(path):
            flat = {key: value for key, value in row.items() if not isinstance(value, (dict, list))}
            for key, value in row.items():
                if isinstance(value, dict):
                    flat.update({key + "_" + field: item for field, item in value.items()})
            records.append(flat)
    if not records:
        raise ValueError("Empty evaluation directory")
    return pd.DataFrame(records)


def intervention_summary(df):
    summaries = []
    groupings = [
        ["family", "severity"],
        ["family", "severity", "target"],
        ["family", "severity", "site"],
    ]
    for keys in groupings:
        for value, group in df.groupby(keys):
            item = dict(zip(keys, value if isinstance(value, tuple) else (value,)))
            item["rows"] = len(group)
            item["patients"] = group.subject.nunique()
            for action in ("remove", "zero", "replace"):
                item[action] = {
                    metric: grouped_mean(group, f"utility_{action}_{metric}")
                    for metric in ("ssim_brain", "ssim_whole", "psnr_brain", "psnr_whole")
                }
            # Paired support differences / sign agreement have exactly the same patients.
            group = group.copy()
            group["support_delta"] = (
                group.utility_remove_ssim_brain - group.utility_remove_ssim_whole
            )
            group["support_sign_agreement"] = (
                np.sign(group.utility_remove_ssim_brain) == np.sign(group.utility_remove_ssim_whole)
            ).astype(float)
            item["brain_minus_whole"] = grouped_mean(group, "support_delta")
            item["support_sign_agreement"] = grouped_mean(group, "support_sign_agreement")
            for action in ("zero", "replace"):
                group["paired_difference"] = (
                    group[f"utility_{action}_ssim_brain"] - group.utility_remove_ssim_brain
                )
                group["sign_agreement"] = (
                    np.sign(group[f"utility_{action}_ssim_brain"])
                    == np.sign(group.utility_remove_ssim_brain)
                ).astype(float)
                item[action + "_minus_remove"] = grouped_mean(group, "paired_difference")
                item[action + "_sign_agreement"] = grouped_mean(group, "sign_agreement")
            summaries.append(item)
    return summaries


def natural_summary(df):
    rows = []
    df = df.copy()
    df["harmful_zero"] = (df.utility_remove_ssim_brain > 0).astype(float)
    df["harmful_margin"] = (df.utility_remove_ssim_brain > DELTA).astype(float)
    groups = [({}, df)]
    for keys in (["site"], ["source", "target"], ["site", "source", "target"]):
        for values, g in df.groupby(keys):
            groups.append((dict(zip(keys, values if isinstance(values, tuple) else (values,))), g))
    for key, g in groups:
        r = {
            **key,
            "harmful_fraction_U_gt_0": grouped_mean(g, "harmful_zero"),
            "harmful_fraction_U_gt_0p002": grouped_mean(g, "harmful_margin"),
            "utility_ssim_brain": grouped_mean(g, "utility_remove_ssim_brain"),
            "addition": {
                m: grouped_mean(g, "clean_addition_" + m)
                for m in ("ssim_brain", "ssim_whole", "psnr_brain", "psnr_whole")
            },
        }
        r["quality_associations"] = {
            q: spearman_ci(g, q, "utility_remove_ssim_brain")
            for q in ("unary", "snr", "ghost_ratio")
        }
        r["quality_levels"] = {q: grouped_mean(g, q) for q in ("unary", "snr", "ghost_ratio")}
        r["keep_fidelity"] = {
            q: grouped_mean(g, "keep_" + q)
            for q in ("ssim_brain", "psnr_brain", "ssim_whole", "psnr_whole")
        }
        rows.append(r)
    return rows


def site_comparisons(df):
    import itertools

    outcomes = []
    strata = [({}, df)]
    for (target, source), g in df.groupby(["target", "source"]):
        strata.append(({"target": target, "source": source}, g))
    for key, group in strata:
        for a, b in itertools.combinations(sorted(group.site.unique()), 2):
            left = group[group.site == a].groupby("subject").utility_remove_ssim_brain.mean().values
            right = (
                group[group.site == b].groupby("subject").utility_remove_ssim_brain.mean().values
            )
            rng = np.random.default_rng(st.SEED)
            delta = np.empty(st.DRAWS)
            for start in range(0, st.DRAWS, 500):
                n = min(500, st.DRAWS - start)
                lv = left[rng.integers(len(left), size=(n, len(left)))].mean(1)
                rv = right[rng.integers(len(right), size=(n, len(right)))].mean(1)
                delta[start : start + n] = rv - lv
            outcomes.append(
                {
                    **key,
                    "site_a": a,
                    "site_b": b,
                    "patients_a": len(left),
                    "patients_b": len(right),
                    "brain_ssim_utility_b_minus_a": float(right.mean() - left.mean()),
                    "ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
                    "interpretation": "site/scanner-associated difference; not a causal scanner effect",
                }
            )
    return outcomes


def fold_map(df, nfold):
    patients = df[["subject", "site"]].drop_duplicates().sort_values("subject")
    rng = np.random.default_rng(st.SEED)
    mapping = {}
    # Offset sites so small cohorts do not all land in fold zero.
    offset = 0
    for site, g in patients.groupby("site"):
        ids = rng.permutation(g.subject.values)
        for i, pid in enumerate(ids):
            mapping[str(pid)] = (i + offset) % nfold
        offset += len(ids)
    return mapping


def intervention_associations(group):
    associations = {
        "mean_utilities": {
            action: {
                metric: grouped_mean(group, f"utility_{action}_{metric}")
                for metric in ("ssim_brain", "ssim_whole", "psnr_brain", "psnr_whole")
            }
            for action in ("remove", "zero", "replace")
        }
    }
    for action in ("zero", "replace"):
        g = group.copy()
        x = f"utility_{action}_ssim_brain"
        y = "utility_remove_ssim_brain"
        g["agreement"] = (np.sign(g[x]) == np.sign(g[y])).astype(float)
        g["difference"] = g[x] - g[y]
        associations[action] = {
            "spearman": spearman_ci(g, x, y),
            "sign_agreement": grouped_mean(g, "agreement"),
            "paired_difference": grouped_mean(g, "difference"),
        }
    return associations


def benefit_cv(df, output, pilot):
    df = df.copy().reset_index(drop=True)
    npatients = df.subject.nunique()
    nfold = min(5, npatients)
    mapping = fold_map(df, nfold)
    if nfold < 2:
        return {"reason": "too few patients for grouped CV"}
    df["fold"] = df.subject.map(mapping)
    df["label"] = (df.utility_remove_ssim_brain > DELTA).astype(int)
    summary = {"folds": mapping, "n_folds": nfold, "pilot": pilot, "models": {}}
    specs = {"unary": ["unary"], "relational": ["relational"], "combined": ["unary", "relational"]}
    covariates = pd.get_dummies(df[["site", "target", "source"]], dtype=float)
    for name, cols in specs.items():
        for adjusted in (False, True):
            tag = name + ("_role_site_adjusted" if adjusted else "")
            x = df[cols].values
            if adjusted:
                x = np.c_[x, covariates.values]
            prob = np.full(len(df), np.nan)
            pred = np.full(len(df), np.nan)
            folds = []
            for f in range(nfold):
                test = df.fold.values == f
                train = ~test
                assert not set(df.subject[train]) & set(df.subject[test])
                detail = {
                    "fold": f,
                    "train_patients": sorted(set(df.subject[train])),
                    "test_patients": sorted(set(df.subject[test])),
                }
                if not test.any() or len(np.unique(df.label[train])) < 2:
                    detail["status"] = "undefined: empty fold or one training class"
                    folds.append(detail)
                    continue
                classifier = make_pipeline(
                    StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=st.SEED)
                )
                weights = 1 / df.loc[train].groupby("subject").subject.transform("size").values
                weights *= len(weights) / weights.sum()
                classifier.fit(x[train], df.label[train], logisticregression__sample_weight=weights)
                prob[test] = classifier.predict_proba(x[test])[:, 1]
                reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                reg.fit(x[train], df.utility_remove_ssim_brain[train], ridge__sample_weight=weights)
                pred[test] = reg.predict(x[test])
                detail["status"] = "fit"
                folds.append(detail)
            good = np.isfinite(prob)
            valid = df[good].copy()
            valid["probability"] = prob[good]
            valid["predicted_utility"] = pred[good]
            if valid.empty:
                summary["models"][tag] = {"reason": "no evaluable folds", "folds": folds}
                continue
            auc, _ = auc_boot(valid.label, valid.probability, valid.subject)
            valid["brier"] = (valid.probability - valid.label) ** 2
            valid["absolute_error"] = abs(valid.predicted_utility - valid.utility_remove_ssim_brain)
            # Every case is one decision: at most one source can be dropped.
            selected = (
                valid.sort_values(
                    ["case_id", "probability", "source_slot"], ascending=[True, False, True]
                )
                .groupby("case_id", sort=False)
                .head(1)
                .copy()
            )
            selected["policy_gain"] = np.where(
                selected.probability > 0.5, selected.utility_remove_ssim_brain, 0.0
            )
            selected["policy_harm"] = (selected.policy_gain < -DELTA).astype(float)
            selected["policy_deletes"] = (selected.probability > 0.5).astype(float)
            summary["models"][tag] = {
                "auroc": auc,
                "brier": grouped_mean(valid, "brier"),
                "benefit_mae": grouped_mean(valid, "absolute_error"),
                "benefit_spearman": spearman_ci(
                    valid, "predicted_utility", "utility_remove_ssim_brain"
                ),
                "policy_gain": grouped_mean(selected, "policy_gain"),
                "policy_harm_rate": grouped_mean(selected, "policy_harm"),
                "policy_deletion_rate": grouped_mean(selected, "policy_deletes"),
                "folds": folds,
                "predicted_rows": int(good.sum()),
                "missing_rows": int((~good).sum()),
            }
            path = output / (tag + "_oof.json")
            records = valid[
                [
                    "subject",
                    "case_id",
                    "source",
                    "family",
                    "severity",
                    "fold",
                    "label",
                    "probability",
                    "predicted_utility",
                    "utility_remove_ssim_brain",
                ]
            ].to_dict("records")
            # Replace the complete out-of-fold prediction file atomically.
            save(path, records)
    return summary


def run(cfg):
    global DELTA
    st.DRAWS = cfg["statistics"]["draws"]
    st.SEED = cfg["statistics"]["seed"]
    DELTA = cfg["statistics"]["delta"]
    out = output_path(cfg, "analysis")
    out.mkdir(parents=True, exist_ok=True)
    df = read_frame(output_path(cfg, "evaluation"))
    natural, synthetic = df[df.family == "natural"], df[df.family != "natural"]
    labeled = synthetic[synthetic.injected == 1]
    if natural.empty or synthetic.empty:
        raise ValueError("Both natural and synthetic cases are required")
    save(out / "interventions.json", intervention_summary(labeled))
    save(out / "designated_source_interventions.json", intervention_associations(labeled))
    save(out / "natural_quality.json", natural_summary(natural))
    save(out / "natural_site_comparisons.json", site_comparisons(natural))
    detection = []
    for (family, severity), group in synthetic.groupby(["family", "severity"]):
        record = {
            "family": family,
            "severity": float(severity),
            "source_attribution": paired_auc(group),
        }
        corrupted = (
            group.groupby("case_id")
            .agg(
                subject=("subject", "first"),
                unary=("unary", "max"),
                relational=("relational", "first"),
            )
            .reset_index()
        )
        clean = (
            natural.groupby("case_id")
            .agg(
                subject=("subject", "first"),
                unary=("unary", "max"),
                relational=("relational", "first"),
            )
            .reset_index()
        )
        corrupted["injected"], clean["injected"] = 1, 0
        record["case_detection"] = paired_auc(pd.concat([corrupted, clean], ignore_index=True))
        detection.append(record)
    save(out / "detection.json", detection)
    for kind, group in [("synthetic", synthetic), ("natural", natural)]:
        sub = out / kind
        sub.mkdir(exist_ok=True)
        save(sub / "benefit_cv.json", benefit_cv(group, sub, False))
        save(sub / "all_source_interventions.json", intervention_associations(group))
    patient = (
        df.groupby(["subject", "site", "target", "source", "family", "severity", "injected"])
        .mean(numeric_only=True)
        .reset_index()
    )
    save(out / "patient_table.json", patient.to_dict("records"))
    return {"patients": int(df.subject.nunique()), "rows": len(df)}


def main(argv=None):
    cfg, _ = parse_config(__doc__, argv)
    print(run(cfg), flush=True)


if __name__ == "__main__":
    main()
