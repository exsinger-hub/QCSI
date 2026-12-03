import numpy as np
import pytest

import lso
from lso import corruptions
from lso.evidence import fit_unary_reference, relational_disagreement, unary_features, unary_score
from lso.stats import auroc, patient_mean
from lso.toy import ToyGenerator, make_case

G = ToyGenerator()


def test_lattice_sizes():
    assert len(lso.nonempty_subsets("ab")) == 3
    assert len(lso.nonempty_subsets("abc")) == 7
    assert lso.leave_one_out(["a", "b", "c"], "b") == frozenset("ac")
    with pytest.raises(ValueError):
        lso.leave_one_out(["a"], "a")


def test_metrics_identity_and_support():
    sources, target = make_case()
    m = lso.reconstruction_metrics(target, target, lso.brain_support(target))
    assert m["ssim_brain"] == pytest.approx(1.0)
    assert m["psnr_brain"] == pytest.approx(120.0)  # MSE floored at 1e-12
    noisy = corruptions.apply_visible(target, "noise", 1.0, np.random.default_rng(0))
    assert lso.reconstruction_metrics(noisy, target)["ssim_brain"] < 0.95


def test_toy_generator_reconstructs_clean_cases():
    sources, target = make_case(acquisition_noise=0.0)
    assert lso.ssim_loss(G(sources, "d"), target) < 1e-6
    sources, target = make_case()
    full = lso.ssim_loss(G(sources, "d"), target)
    assert all(full < lso.ssim_loss(G({k: v for k, v in sources.items() if k != r}, "d"), target) for r in sources)


def test_utility_sign_and_decomposition_identity():
    sources, target = make_case(seed=1)
    bad = dict(sources)
    bad["b"] = corruptions.apply_visible(sources["b"], "noise", 1.0, np.random.default_rng(1))
    U = lso.leave_one_out_utility(G, bad, "d", target)
    assert U["b"] > lso.DELTA and lso.classify(U["b"]) == "harmful"
    dec = lso.harm_information(G, bad, sources["b"], "b", "d", target)
    assert dec.U == pytest.approx(dec.H - dec.V, abs=1e-12)
    assert dec.U == pytest.approx(U["b"], abs=1e-12)
    assert dec.deletion_helps


def test_action_losses_cover_lattice():
    sources, target = make_case(seed=2)
    losses = lso.action_losses(G, sources, "d", target)
    assert len(losses) == 7
    deltas = lso.signed_utilities(losses, frozenset(sources))
    assert deltas[frozenset(sources)] == 0.0


def test_lso_flags_the_corrupted_source_without_the_target():
    sources, target = make_case(seed=3)
    bad = dict(sources)
    bad["c"] = corruptions.subject_swap(sources["c"], make_case(seed=99)[0]["c"])
    D = lso.pseudo_target_effects(G, bad)
    assert set(D["c"]) == {"a", "b"}
    scores = lso.lso_scores(G, bad)
    assert max(scores, key=scores.get) == "c" and scores["c"] > 0
    with pytest.raises(ValueError):
        lso.lso_scores(G, {"a": bad["a"], "b": bad["b"]})


def test_threshold_policy():
    rng = np.random.default_rng(0)
    n = 200
    utility = rng.normal(0, 0.01, (n, 3))
    utility[:, 0] += 0.02
    scores = utility + rng.normal(0, 0.005, (n, 3))
    patients = np.repeat(np.arange(40), 5)
    tau, train_gain = lso.select_threshold(scores, utility, patients)
    gain, act = lso.apply_threshold(scores, utility, tau)
    out = lso.policy_outcomes(gain, act, patients)
    assert train_gain > 0 and out["gain"] == pytest.approx(train_gain)
    keep_tau, keep_gain = lso.select_threshold(-np.abs(scores) - 2, -np.abs(utility), patients)
    assert np.isinf(keep_tau) and keep_gain == 0


def test_corruptions_identity_and_range():
    sources, _ = make_case()
    x = sources["a"].astype(np.float32)
    for fam in corruptions.VISIBLE:
        assert np.array_equal(corruptions.apply_visible(x, fam, 0.0), x)
        y = corruptions.apply_visible(x, fam, 1.0, np.random.default_rng(0))
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    shifted = corruptions.misregister(x, 3, -2, 5)
    assert shifted.shape == x.shape and not np.array_equal(shifted, x)


def test_evidence_and_stats():
    sources, _ = make_case(seed=4)
    feats = [unary_features(make_case(seed=s)[0]["a"]) for s in range(5)]
    ref = fit_unary_reference({"a": feats})
    assert unary_score(sources["a"], ref["a"]) >= 0
    rel = relational_disagreement(G, sources)
    assert set(rel) == set(sources)
    assert auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auroc([1, 1, 1, 1], [1, 0, 1, 0]) == 0.5
    est = patient_mean(["p1", "p1", "p2"], [1.0, 3.0, 4.0], draws=200)
    assert est["mean"] == pytest.approx(3.0) and est["n_units"] == 2
