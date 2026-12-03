"""Six scientific endpoint groups; keys match the frozen N1_results.json."""

import numpy as np
from .statistics import LOO_CODES, utility, signed_shapley, correlations


def compute(d, val, stats):
    effect = stats.effect
    paired_auc = stats.paired_auc
    auc = stats.auc
    cluster_spearman = stats.cluster_spearman
    learned_benefit = stats.learned_benefit
    roi = d["roi"]
    r3 = np.repeat(roi, 3)
    u = utility(d)
    cloud = d["cloud_fraction"]
    optical_u = u[:, 1:].reshape(-1)
    own = cloud.reshape(-1)
    other = np.stack(
        [cloud[:, [j for j in range(3) if j != i]].min(1) for i in range(3)], 1
    ).reshape(-1)
    headline = (own >= stats.cloudy_min) & (other <= stats.clearer_peer_max)
    curve = []
    for lo, hi in zip(stats.bins[:-1], stats.bins[1:]):
        selection = (own >= lo) & (own < hi)
        row = {
            "bin": [lo, min(hi, 1)],
            "optical_loo": effect(r3, optical_u, selection),
            "peer_strata": {},
        }
        for name, peer in [
            ("clear_le_0.1", other <= stats.clearer_peer_max),
            ("middle_0.1_to_0.5", (other > stats.clearer_peer_max) & (other <= stats.cloudy_min)),
            ("cloudy_gt_0.5", other > stats.cloudy_min),
        ]:
            row["peer_strata"][name] = effect(r3, optical_u, selection & peer)
        row["by_date"] = {
            f"opt{i+1}": effect(roi, u[:, i + 1], (cloud[:, i] >= lo) & (cloud[:, i] < hi))
            for i in range(3)
        }
        curve.append(row)
    e2 = {
        "utility_sign": "positive = deletion helps",
        "headline_cloudy_with_clearer_peer": effect(r3, optical_u, headline),
        "cloudy_without_clearer_peer": effect(
            r3, optical_u, (own >= stats.cloudy_min) & (other > stats.clearer_peer_max)
        ),
        "all_optical": effect(r3, optical_u),
        "own_cloud_curve": curve,
        "by_date": {f"opt{i+1}": effect(roi, u[:, i + 1]) for i in range(3)},
    }
    e2["headline_secondary_metrics"] = {
        m: effect(r3, utility(d, m)[:, 1:].reshape(-1), headline) for m in ["psnr", "sam"]
    }
    e1 = {
        m: {"patch_mean": float(d[m][:, 14].mean()), "roi_macro": effect(roi, d[m][:, 14])}
        for m in ["ssim", "psnr", "sam", "mae", "rmse"]
    }
    e3 = {
        "overall": {m: effect(roi, utility(d, m)[:, 0]) for m in ["ssim", "psnr", "sam"]},
        "by_minimum_optical_cloud": [
            {
                "bin": [lo, min(hi, 1)],
                "utility": effect(roi, u[:, 0], (cloud.min(1) >= lo) & (cloud.min(1) < hi)),
            }
            for lo, hi in zip(stats.bins[:-1], stats.bins[1:])
        ],
    }
    quality = d["ssim"]
    best = quality.max(1)
    single = quality[:, np.array([15] + LOO_CODES) - 1].max(1)
    assert np.all(best >= single - 1e-8)
    shap = signed_shapley(quality, d["empty_ssim"])
    shap0 = signed_shapley(quality, np.zeros(len(quality)))
    categories = lambda x: np.where(x > stats.delta, 1, np.where(x < -stats.delta, -1, 0))
    e4 = {
        "lattice_extra_over_best_keep_or_single": effect(roi, best - single),
        "lattice_gain_over_keep": effect(roi, best - quality[:, 14]),
        "best_single_gain_over_keep": effect(roi, single - quality[:, 14]),
        "loo_vs_negative_shapley": {
            "per_case_spearman": effect(roi, correlations(u, shap)),
            "most_harmful_source_agreement": effect(
                roi, (u.argmax(1) == shap.argmax(1)).astype(float)
            ),
            "sign_agreement": effect(roi, (np.sign(u) == np.sign(shap)).mean(1)),
            "three_way_sign_agreement": effect(roi, (categories(u) == categories(shap)).mean(1)),
            "empty_Q_zero_sign_sensitivity": effect(roi, (np.sign(u) == np.sign(shap0)).mean(1)),
        },
        "oracle_actions": {},
    }
    # Highest quality; ties prefer retaining more sources, then lower bit code.
    codes = sorted(range(1, 16), key=lambda c: (-bin(c).count("1"), c))
    winners = np.array(
        [next(c for c in codes if abs(row[c - 1] - mx) < 1e-10) for row, mx in zip(quality, best)]
    )
    for margin in [0, stats.delta]:
        actions = np.where(best - quality[:, 14] > margin, winners, 15)
        gain = quality[np.arange(len(quality)), actions - 1] - quality[:, 14]
        e4["oracle_actions"][str(margin)] = {
            "gain": effect(roi, gain),
            "subset_counts": {str(c): int(np.sum(actions == c)) for c in range(1, 16)},
            "size_fractions_roi": {
                str(k): effect(
                    roi, np.array([bin(int(c)).count("1") == k for c in actions]).astype(float)
                )
                for k in range(1, 5)
            },
        }
    label = optical_u > stats.delta
    e5 = {
        "harm_definition": f"LOO SSIM utility > {stats.delta:g}",
        "optical_raw_scores": paired_auc(
            r3, d["cloud_score"].reshape(-1), d["relation"][:, 1:].reshape(-1), label
        ),
        "optical_by_date": {
            f"opt{i+1}": paired_auc(
                roi, d["cloud_score"][:, i], d["relation"][:, i + 1], u[:, i + 1] > stats.delta
            )
            for i in range(3)
        },
        "SAR_relational_only": auc(roi, d["relation"][:, 0], u[:, 0] > stats.delta)[0],
        "all_four_relational_only": auc(
            np.repeat(roi, 4), d["relation"].reshape(-1), u.reshape(-1) > stats.delta
        )[0],
        "useful_optical_negative_scores": paired_auc(
            r3,
            -d["cloud_score"].reshape(-1),
            -d["relation"][:, 1:].reshape(-1),
            optical_u < -stats.delta,
        ),
        "benefit_prediction": learned_benefit(val, d),
    }
    zero = d["zero_ssim"] - quality[:, 14, None]
    z = zero.reshape(-1)
    e6 = {
        "removal": effect(r3, optical_u),
        "zero_fill": effect(r3, z),
        "zero_minus_removal": effect(r3, z - optical_u),
        "sign_agreement": effect(r3, (np.sign(z) == np.sign(optical_u)).astype(float)),
        "roi_macro_spearman": cluster_spearman(r3, z, optical_u),
        "headline_zero_minus_removal": effect(r3, z - optical_u, headline),
        "by_date": {
            f"opt{i+1}": {
                "removal": effect(roi, u[:, i + 1]),
                "zero_fill": effect(roi, zero[:, i]),
                "zero_minus_removal": effect(roi, zero[:, i] - u[:, i + 1]),
                "sign_agreement": effect(
                    roi, (np.sign(zero[:, i]) == np.sign(u[:, i + 1])).astype(float)
                ),
                "roi_macro_spearman": cluster_spearman(roi, zero[:, i], u[:, i + 1]),
                "headline_zero_minus_removal": effect(
                    roi, zero[:, i] - u[:, i + 1], headline.reshape(-1, 3)[:, i]
                ),
                "own_cloud_curve": [
                    {
                        "bin": [lo, min(hi, 1)],
                        "zero_minus_removal": effect(
                            roi, zero[:, i] - u[:, i + 1], (cloud[:, i] >= lo) & (cloud[:, i] < hi)
                        ),
                    }
                    for lo, hi in zip(stats.bins[:-1], stats.bins[1:])
                ],
            }
            for i in range(3)
        },
        "own_cloud_curve": [
            {
                "bin": [lo, min(hi, 1)],
                "zero_minus_removal": effect(r3, z - optical_u, (own >= lo) & (own < hi)),
            }
            for lo, hi in zip(stats.bins[:-1], stats.bins[1:])
        ],
    }
    return {
        "E1_keep_all": e1,
        "E2_optical_value": e2,
        "E3_SAR_value": e3,
        "E4_full_lattice": e4,
        "E5_harm_detection_and_benefit_prediction": e5,
        "E6_zero_fill_vs_removal": e6,
    }
