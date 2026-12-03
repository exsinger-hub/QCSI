"""ROI-cluster inference used by results/sen12mscrts/results/N1_results.json."""

import math
import numpy as np
from scipy.stats import rankdata

LOO_CODES = [14, 13, 11, 7]


def signed_shapley(quality, empty):
    q = np.column_stack([empty, quality]).astype(float)
    contribution = np.zeros((len(q), 4))
    for i in range(4):
        for a in range(16):
            if a & (1 << i):
                continue
            n = bin(a).count("1")
            weight = math.factorial(n) * math.factorial(3 - n) / math.factorial(4)
            contribution[:, i] += weight * (q[:, a | (1 << i)] - q[:, a])
    assert np.allclose(contribution.sum(1), q[:, 15] - q[:, 0], atol=1e-7)
    return -contribution


def correlations(a, b):
    a, b = rankdata(a, axis=1), rankdata(b, axis=1)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    denom = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.divide((a * b).sum(1), denom, out=np.full(len(a), np.nan), where=denom > 0)


def utility(d, metric="ssim"):
    x = d[metric][:, np.array(LOO_CODES) - 1] - d[metric][:, 14, None]
    return -x if metric in ["sam", "mae", "rmse"] else x


class Statistics:
    def __init__(self, cfg):
        opts = cfg["analysis"]
        self.draws = opts["bootstrap_draws"]
        self.seed = opts["bootstrap_seed"]
        self.fit_seed = cfg["seed"]
        self.delta = opts["delta"]
        self.bins = opts["cloud_bins"]
        self.cloudy_min = opts["cloudy_min"]
        self.clearer_peer_max = opts["clearer_peer_max"]
        self.logistic_C = opts["logistic_C"]
        self.logistic_max_iter = opts["logistic_max_iter"]
        self.counts = {}

    def boot_weights(self, n):
        return np.random.default_rng(self.seed).multinomial(n, np.full(n, 1 / n), size=self.draws)

    def effect(self, roi, values, selection=None):
        roi = np.asarray(roi)
        values = np.asarray(values, dtype=float)
        sel = (
            np.isfinite(values)
            if selection is None
            else np.asarray(selection, dtype=bool) & np.isfinite(values)
        )
        means = {str(r): float(values[sel & (roi == r)].mean()) for r in np.unique(roi[sel])}
        v = np.array(list(means.values()))
        result = {
            "mean": float(v.mean()) if len(v) else None,
            "ci95": None,
            "n_roi": len(v),
            "n_units": int(sel.sum()),
            "roi_means": means,
        }
        if len(v) >= 3:
            result["ci95"] = np.percentile(
                self.boot_weights(len(v)) @ v / len(v), [2.5, 97.5]
            ).tolist()
        else:
            result["interval_reason"] = "fewer_than_3_rois"
        self.counts[id(result)] = {
            str(r): int(np.sum(sel & (roi == r))) for r in np.unique(roi[sel])
        }
        return result

    def auc(self, roi, score, label):
        roi, score, label = (np.asarray(roi), np.asarray(score), np.asarray(label, dtype=bool))
        finite = np.isfinite(score)
        roi, score, label = (roi[finite], score[finite], label[finite])
        groups = np.unique(roi)
        n = len(groups)
        positives = [score[(roi == r) & label] for r in groups]
        negatives = [np.sort(score[(roi == r) & ~label]) for r in groups]
        p = np.array([len(x) for x in positives], dtype=float)
        q = np.array([len(x) for x in negatives], dtype=float)
        rec = {
            "auroc": None,
            "ci95": None,
            "n_roi": n,
            "n_positive": int(p.sum()),
            "n_negative": int(q.sum()),
            "bootstrap_draws": self.draws,
            "valid_bootstrap_draws": 0,
        }
        if not p.sum() or not q.sum():
            rec["reason"] = "single_class_or_empty"
            return (rec, None)
        kernel = np.array(
            [
                [
                    np.sum(
                        np.searchsorted(neg, pos, side="left")
                        + np.searchsorted(neg, pos, side="right")
                    )
                    / 2
                    for neg in negatives
                ]
                for pos in positives
            ]
        )
        rec["auroc"] = float(kernel.sum() / (p.sum() * q.sum()))
        w = self.boot_weights(n)
        denominator = w @ p * (w @ q)
        boot = np.full(self.draws, np.nan)
        valid = denominator > 0
        boot[valid] = np.einsum("bi,ij,bj->b", w[valid], kernel, w[valid]) / denominator[valid]
        rec["valid_bootstrap_draws"] = int(valid.sum())
        if n >= 3 and valid.any():
            rec["ci95"] = np.percentile(boot[valid], [2.5, 97.5]).tolist()
        else:
            rec["interval_reason"] = "fewer_than_3_rois_or_no_valid_bootstrap"
        return (rec, boot)

    def paired_auc(self, roi, a, b, label):
        ar, ab = self.auc(roi, a, label)
        br, bb = self.auc(roi, b, label)
        difference = {"mean": None, "ci95": None}
        if ab is not None and bb is not None:
            good = np.isfinite(ab) & np.isfinite(bb)
            difference["mean"] = br["auroc"] - ar["auroc"]
            if len(np.unique(roi)) >= 3 and good.any():
                difference["ci95"] = np.percentile((bb - ab)[good], [2.5, 97.5]).tolist()
        return {"unary": ar, "relational": br, "relational_minus_unary": difference}

    def cluster_spearman(self, roi, a, b):
        values = []
        names = []
        for r in np.unique(roi):
            s = roi == r
            values.append(correlations(a[s][None], b[s][None])[0])
            names.append(r)
        return self.effect(np.array(names), np.array(values))

    def learned_benefit(self, val, test):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        y = utility(val)[:, 1:].reshape(-1) > self.delta
        label = utility(test)[:, 1:].reshape(-1) > self.delta
        vr, tr = (np.repeat(val["roi"], 3), np.repeat(test["roi"], 3))
        x = np.column_stack([val["cloud_score"].reshape(-1), val["relation"][:, 1:].reshape(-1)])
        z = np.column_stack([test["cloud_score"].reshape(-1), test["relation"][:, 1:].reshape(-1)])
        result = {
            "fit_split": "official_validation",
            "evaluate_split": "official_test",
            "threshold": self.delta,
            "n_fit_positive": int(y.sum()),
            "n_fit_negative": int((~y).sum()),
            "models": {},
        }
        if len(np.unique(y)) < 2:
            result["status"] = "undefined_validation_single_class"
            return result
        w = np.zeros(len(vr))
        for r in np.unique(vr):
            w[vr == r] = len(vr) / (len(np.unique(vr)) * np.sum(vr == r))
        for name, cols in [("unary", [0]), ("relational", [1]), ("combined", [0, 1])]:
            scaler = StandardScaler().fit(x[:, cols], sample_weight=w)
            model = LogisticRegression(
                C=self.logistic_C, random_state=self.fit_seed, max_iter=self.logistic_max_iter
            )
            model.fit(scaler.transform(x[:, cols]), y, sample_weight=w)
            probability = model.predict_proba(scaler.transform(z[:, cols]))[:, 1]
            rec = self.auc(tr, probability, label)[0]
            rec.update(
                coef=model.coef_.tolist(),
                intercept=model.intercept_.tolist(),
                standardization_mean=scaler.mean_.tolist(),
                standardization_scale=scaler.scale_.tolist(),
            )
            result["models"][name] = rec
        result["status"] = "complete"
        return result
