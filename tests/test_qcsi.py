from __future__ import annotations

import math
import unittest

import numpy as np

from qcsi.corruptions import apply_visible, subject_swap
from qcsi.evidence import fit_unary_reference, unary_features
from qcsi.lattice import nonempty_subsets
from qcsi.toy import ToyGenerator, make_case
from qcsi.certification import (
    BonferroniCalibrator,
    CalibrationThresholds,
    FrozenThresholds,
    certify_and_select,
    executable_oracle,
    fit_frozen_thresholds,
)
from qcsi.contracts import compute_aurc, compute_bade, evaluate_four_contracts
from qcsi.evidence import (
    extract_dual_channel_evidence,
    fit_relational_reference,
    target_space_disagreement,
)
from qcsi.execution import hemis_aggregate_numpy, matched_soft_weights, physical_regenerate


class TestQCSICore(unittest.TestCase):
    def setUp(self):
        self.G = ToyGenerator()
        self.roles = ("a", "b", "c")
        self.target = "d"
        self.subjects = [make_case(roles=self.roles, target=self.target, seed=i)[0] for i in range(6)]
        clean_by_role = {
            r: [unary_features(s[r]) for s in self.subjects[:4]]
            for r in self.roles
        }
        self.unary_refs = fit_unary_reference(clean_by_role)
        clean_d = []
        for s in self.subjects[:4]:
            d = target_space_disagreement(self.G, {r: s[r] for r in self.roles}, self.target)
            clean_d.extend(d.values())
        self.rel_ref = fit_relational_reference(clean_d)

    def test_proposition1_k2_tie_and_disable(self):
        s0, s1 = self.subjects[4], self.subjects[5]
        sources_k2 = {"a": s0["a"], "b": s1["b"]}
        d2 = target_space_disagreement(self.G, sources_k2, self.target)
        self.assertTrue(math.isclose(d2["a"], d2["b"], rel_tol=1e-9, abs_tol=1e-12))

        ev2 = extract_dual_channel_evidence(self.G, sources_k2, self.target, self.unary_refs, self.rel_ref)
        self.assertEqual(ev2.cardinality, 2)
        self.assertEqual(ev2.relational["a"], 0.0)
        self.assertEqual(ev2.relational["b"], 0.0)

    def test_k3_relational_identifies_subject_swap(self):
        s0, s1 = self.subjects[4], self.subjects[5]
        sources = {"a": s0["a"], "b": s1["b"], "c": s0["c"]}
        ev = extract_dual_channel_evidence(self.G, sources, self.target, self.unary_refs, self.rel_ref)
        self.assertGreater(ev.raw_relational["b"], ev.raw_relational["a"])
        self.assertGreater(ev.raw_relational["b"], ev.raw_relational["c"])
        self.assertGreater(ev.relational["b"], ev.relational["a"])

    def test_certification_drop_keep_abstain_and_tiebreak(self):
        S = frozenset({"a", "b", "c"})
        A_drop_b = frozenset({"a", "c"})
        A_single_a = frozenset({"a"})
        frozen = FrozenThresholds(gamma_t=0.20, tau_by_k={1: 0.22, 2: 0.18, 3: 0.16}, delta_gain=0.005, eps_L=0.002)
        calib = CalibrationThresholds(alpha=0.10, n_tests=7, q_loss=0.01, q_gain=0.005)

        pred = {S: 0.12, A_drop_b: 0.05, A_single_a: 0.049}
        res = certify_and_select(S, pred, frozen, calib)
        self.assertEqual(res.action_type, "drop")
        self.assertEqual(res.selected, A_drop_b)

        pred_clean = {S: 0.06, A_drop_b: 0.07, A_single_a: 0.11}
        res_clean = certify_and_select(S, pred_clean, frozen, calib)
        self.assertEqual(res_clean.action_type, "keep_all")
        self.assertEqual(res_clean.selected, S)

        pred_bad = {S: 0.30, A_drop_b: 0.25, A_single_a: 0.22}
        res_bad = certify_and_select(S, pred_bad, frozen, calib)
        self.assertEqual(res_bad.action_type, "abstain")
        self.assertIsNone(res_bad.selected)

    def test_bonferroni_calibrator_empirical_coverage(self):
        rng = np.random.default_rng(2027)
        n_pats = 80
        n_actions = 7
        pats = np.repeat(np.arange(n_pats), 2)
        pred_L = rng.uniform(0.05, 0.15, size=(len(pats), n_actions))
        true_L = pred_L + rng.normal(0.0, 0.01, size=(len(pats), n_actions))
        pred_D = pred_L[:, -1:] - pred_L
        true_D = true_L[:, -1:] - true_L

        cal = BonferroniCalibrator(alpha=0.10).fit(
            pats[:100], pred_L[:100], true_L[:100], pred_D[:100], true_D[:100]
        )
        u_ok = np.all(true_L[100:] <= pred_L[100:] + cal.q_loss, axis=1)
        b_ok = np.all(true_D[100:] >= pred_D[100:] - cal.q_gain, axis=1)
        joint_cov = float(np.mean(u_ok & b_ok))
        self.assertGreaterEqual(joint_cov, 0.80)

    def test_physical_bade_zero_vs_matched_soft_leakage(self):
        s0, s1 = self.subjects[4], self.subjects[5]
        clean_C = {"a": s0["a"], "c": s0["c"]}
        img_clean = physical_regenerate(self.G, clean_C, frozenset({"a", "c"}), self.target)

        obs_S = {"a": s0["a"], "b": s1["b"], "c": s0["c"]}
        img_phys = physical_regenerate(self.G, obs_S, frozenset({"a", "c"}), self.target)
        self.assertEqual(compute_bade(img_phys, img_clean), 0.0)

        pred_losses = {A: (0.05 if A == frozenset({"a", "c"}) else 0.12) for A in nonempty_subsets(self.roles)}
        _, w = matched_soft_weights(pred_losses, self.roles, temperature=1.0)
        self.assertGreater(w["b"], 0.0)

        mu, var = hemis_aggregate_numpy(obs_S, w)
        self.assertEqual(mu.shape, s0["a"].shape)
        self.assertTrue(np.all(var >= 0.0))

    def test_four_contracts_and_aurc(self):
        pats = [f"p{i}" for i in range(20)]
        rng = np.random.default_rng(7)
        L_orac = rng.uniform(0.04, 0.08, size=20)
        L_keep = L_orac + rng.uniform(0.01, 0.05, size=20)
        L_exec = L_orac + rng.uniform(0.0, 0.015, size=20)
        res = evaluate_four_contracts(
            patients=pats,
            executed_losses=L_exec,
            oracle_losses=L_orac,
            keep_all_losses=L_keep,
            accepted_mask=[True] * 18 + [False] * 2,
            is_harmful_case=[True] * 12 + [False] * 8,
            dropped_harmful_correctly=[True] * 10 + [False] * 10,
            is_clean_case=[False] * 12 + [True] * 8,
            dropped_any_on_clean=[False] * 19 + [True],
            bade_values=rng.uniform(0.0, 0.005, size=20),
            confidences=rng.uniform(0.5, 1.0, size=20),
            n_boot=500,
        )
        self.assertLess(res["R_act"]["mean"], res["keep_all_R_act"]["mean"])
        self.assertGreater(res["oracle_margin_recovery"], 0.5)
        self.assertGreaterEqual(res["AURC"], 0.0)
        self.assertLessEqual(res["R_act"]["ci95"][0], res["R_act"]["mean"])
        self.assertGreaterEqual(res["R_act"]["ci95"][1], res["R_act"]["mean"])
        self.assertGreaterEqual(compute_aurc([0.01, 0.05, 0.02], [0.9, 0.1, 0.5]), 0.0)


try:
    import torch
    from qcsi.generator import HeMISFiLMUNet
    from qcsi.models import SignedMonotoneProposer, SubsetValueVerifier, hemis_matched_soft_torch
    from qcsi.vipr import VIPRRegularizer
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestQCSITorch(unittest.TestCase):
    def test_proposer_param_count_and_monotonicity(self):
        prop = SignedMonotoneProposer(n_targets=4)
        n_params = sum(p.numel() for p in prop.parameters() if p.requires_grad)
        self.assertEqual(n_params, 20)

        t_ids = torch.tensor([0, 1])
        u_low = torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
        u_high = torch.tensor([[2.0, 0.5, 0.5], [2.0, 0.5, 0.5]])
        c = torch.zeros_like(u_low)
        z_low = prop(u_low, c, t_ids, cardinality=3)
        z_high = prop(u_high, c, t_ids, cardinality=3)
        self.assertTrue(torch.all(z_high[:, 0] > z_low[:, 0]))

        z_k2_a = prop(u_low[:, :2], torch.zeros(2, 2), t_ids, cardinality=2)
        z_k2_b = prop(u_low[:, :2], torch.full((2, 2), 99.0), t_ids, cardinality=2)
        self.assertTrue(torch.allclose(z_k2_a, z_k2_b))

    def test_verifier_permutation_invariance(self):
        torch.manual_seed(0)
        ver = SubsetValueVerifier(source_feat_dim=3, n_targets=4, max_cardinality=3, n_guardrails=2)
        feats = torch.randn(3, 3, 3)
        mask = torch.tensor([[[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1]]] * 3, dtype=torch.float32)
        t_ids = torch.tensor([0, 1, 2])

        L1, g1 = ver(feats, mask, t_ids)
        perm = torch.tensor([2, 0, 1])
        L2, g2 = ver(feats[:, perm, :], mask[:, :, perm], t_ids)
        self.assertTrue(torch.allclose(L1, L2, atol=1e-6))
        self.assertTrue(torch.allclose(g1, g2, atol=1e-6))

    def test_matched_soft_torch_and_vipr_gradients(self):
        src_feats = torch.randn(2, 3, 16, 8, 8, requires_grad=True)
        pred_L = torch.tensor([[0.12, 0.05, 0.09], [0.06, 0.14, 0.07]])
        mask = torch.tensor([[[1, 1, 1], [1, 0, 1], [0, 1, 1]]] * 2, dtype=torch.float32)
        mu_w, var_w, w = hemis_matched_soft_torch(src_feats, pred_L, mask, temperature=1.0)
        self.assertEqual(mu_w.shape, (2, 16, 8, 8))
        self.assertTrue(torch.all(var_w >= 0.0))
        mu_w.sum().backward()
        self.assertIsNotNone(src_feats.grad)

        vipr = VIPRRegularizer(embed_dim=64, proj_dim=32, temperature=0.07)
        gen_emb = torch.randn(4, 64, requires_grad=True)
        txt_proto = torch.randn(4, 64, requires_grad=True)
        ref_emb = torch.randn(4, 64, requires_grad=True)
        loss = vipr(gen_emb, torch.tensor([0, 1, 2, 3]), txt_proto, ref_emb)
        loss.backward()
        self.assertIsNotNone(gen_emb.grad)
        self.assertIsNone(txt_proto.grad)
        self.assertIsNone(ref_emb.grad)

    def test_hemis_film_unet_shapes_and_physical_deletion(self):
        torch.manual_seed(0)
        gen = HeMISFiLMUNet(
            n_roles=4, n_targets=4, in_ch=1, out_ch=1,
            feature_dim=64, base_ch=16, cond_dim=32, per_role_encoders=True,
        ).eval()
        x = torch.rand(1, 3, 1, 64, 64)
        roles = torch.tensor([[0, 1, 2]])
        target = torch.tensor([3])

        feats = gen.encode_sources(x, role_ids=roles)
        self.assertEqual(feats.shape, (1, 3, 64, 16, 16))

        mask = torch.tensor([[1, 0, 1]], dtype=torch.bool)
        out_clean = gen(x, target, role_ids=roles, active_mask=mask)
        self.assertEqual(out_clean.shape, (1, 1, 64, 64))
        self.assertTrue(torch.all((out_clean >= 0.0) & (out_clean <= 1.0)))

        x_corrupt_dropped = x.clone()
        x_corrupt_dropped[:, 1] = 1e4
        out_corrupt = gen(x_corrupt_dropped, target, role_ids=roles, active_mask=mask)
        self.assertTrue(torch.equal(out_clean, out_corrupt))

        soft_w = torch.tensor([[0.45, 0.10, 0.45]])
        out_soft_a = gen(x, target, role_ids=roles, soft_weights=soft_w)
        out_soft_b = gen(x_corrupt_dropped, target, role_ids=roles, soft_weights=soft_w)
        self.assertFalse(torch.allclose(out_soft_a, out_soft_b))

    def test_hemis_film_unet_paper_256_grid_and_wrapper(self):
        torch.manual_seed(1)
        gen = HeMISFiLMUNet(
            n_roles=4, n_targets=4, in_ch=1, out_ch=1,
            feature_dim=256, base_ch=32, cond_dim=64, per_role_encoders=False,
        )
        x = torch.rand(1, 3, 1, 256, 256, requires_grad=True)
        feats = gen.encode_sources(x)
        self.assertEqual(feats.shape, (1, 3, 256, 64, 64))
        out = gen(x, torch.tensor([0]))
        self.assertEqual(out.shape, (1, 1, 256, 256))
        out.mean().backward()
        self.assertIsNotNone(x.grad)

        role_map = {"t1n": 0, "t1c": 1, "t2w": 2, "t2f": 3}
        wrapped = gen.as_subset_generator(role_map, device="cpu")
        img = wrapped({"t1n": np.random.rand(64, 64), "t2w": np.random.rand(64, 64)}, "t1c")
        self.assertEqual(img.shape, (64, 64))
        self.assertTrue(np.all((img >= 0.0) & (img <= 1.0)))


if __name__ == "__main__":
    unittest.main()
