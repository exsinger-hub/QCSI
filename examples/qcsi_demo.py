from __future__ import annotations

import numpy as np

from qcsi.corruptions import apply_visible, subject_swap
from qcsi.evidence import fit_unary_reference, unary_features
from qcsi.lattice import action_losses, nonempty_subsets
from qcsi.toy import ToyGenerator, make_case
from qcsi.certification import (
    BonferroniCalibrator,
    certify_and_select,
    executable_oracle,
    fit_frozen_thresholds,
)
from qcsi.contracts import compute_bade, evaluate_four_contracts
from qcsi.evidence import (
    extract_dual_channel_evidence,
    fit_relational_reference,
    target_space_disagreement,
)
from qcsi.execution import physical_regenerate


def build_synthetic_cohort(n_patients: int = 75, seed: int = 2027):
    G = ToyGenerator()
    roles = ("a", "b", "c")
    target = "d"
    subsets = nonempty_subsets(roles)
    full_S = frozenset(roles)
    rng_subj = np.random.default_rng(seed)
    raw = [
        make_case(roles=roles, target=target, seed=i, acquisition_noise=float(rng_subj.uniform(0.02, 0.09)))
        for i in range(n_patients)
    ]
    subjects = [x[0] for x in raw]
    refs = [x[1] for x in raw]

    train_ids = list(range(0, 30))
    cal_ids = list(range(30, 55))
    test_ids = list(range(55, n_patients))

    clean_by_role = {r: [unary_features(subjects[i][r]) for i in train_ids] for r in roles}
    unary_refs = fit_unary_reference(clean_by_role)
    clean_d = []
    clean_keep_losses = []
    clean_losses_by_k = {1: [], 2: [], 3: []}
    for i in train_ids:
        src = {r: subjects[i][r] for r in roles}
        clean_d.extend(target_space_disagreement(G, src, target).values())
        al = action_losses(G, src, target, refs[i])
        clean_keep_losses.append(al[full_S])
        for A, loss_val in al.items():
            clean_losses_by_k[len(A)].append(loss_val)

    rel_ref = fit_relational_reference(clean_d)
    frozen = fit_frozen_thresholds(clean_keep_losses, clean_losses_by_k)

    def make_cases(pids):
        cases = []
        rng = np.random.default_rng(seed + pids[0])
        for i in pids:
            s = subjects[i]
            other = subjects[(i + 1) % n_patients]
            specs = [
                ("clean", None, {r: s[r] for r in roles}),
                ("swap_b", "b", {"a": s["a"], "b": subject_swap(s["b"], other["b"]), "c": s["c"]}),
                ("dropout_c", "c", {"a": s["a"], "b": s["b"], "c": apply_visible(s["c"], "dropout", 1.0, rng)}),
            ]
            for kind, bad_role, src in specs:
                ev = extract_dual_channel_evidence(G, src, target, unary_refs, rel_ref)
                al = action_losses(G, src, target, refs[i])
                cases.append((f"pat_{i}", kind, bad_role, src, refs[i], ev, al))
        return cases

    return G, roles, target, subsets, full_S, frozen, make_cases(train_ids), make_cases(cal_ids), make_cases(test_ids)


def main():
    G, roles, target, subsets, full_S, frozen, train_cases, cal_cases, test_cases = build_synthetic_cohort()
    sub_masks = np.asarray([[1.0 if r in A else 0.0 for r in roles] for A in subsets], dtype=np.float32)

    try:
        import torch
        from qcsi.models import SignedMonotoneProposer, SubsetValueVerifier

        torch.manual_seed(2027)
        proposer = SignedMonotoneProposer(n_targets=1)
        verifier = SubsetValueVerifier(source_feat_dim=3, n_targets=1, max_cardinality=3, n_guardrails=0)

        def to_tensors(cases):
            U = torch.tensor([[c[5].unary[r] for r in roles] for c in cases], dtype=torch.float32)
            C = torch.tensor([[c[5].relational[r] for r in roles] for c in cases], dtype=torch.float32)
            L_all = torch.tensor([[c[6][A] for A in subsets] for c in cases], dtype=torch.float32)
            L_a1 = torch.tensor(
                [[c[6][full_S]] + [c[6][full_S - {r}] for r in roles] for c in cases],
                dtype=torch.float32,
            )
            T = torch.zeros(len(cases), dtype=torch.long)
            M = torch.tensor(sub_masks, dtype=torch.float32).unsqueeze(0).expand(len(cases), -1, -1)
            return U, C, L_all, L_a1, T, M

        U_tr, C_tr, L_tr, La1_tr, T_tr, M_tr = to_tensors(train_cases)
        loo_gains = La1_tr[:, :1] - La1_tr[:, 1:]
        proposer.freeze_orientations_from_training_gains(T_tr, torch.full_like(T_tr, 3), U_tr, C_tr, loo_gains)

        opt_p = torch.optim.Adam(proposer.parameters(), lr=5e-2)
        for _ in range(120):
            z = proposer(U_tr, C_tr, T_tr, cardinality=3)
            loss_p = proposer.routing_loss(z, La1_tr, delta=frozen.delta)
            opt_p.zero_grad(); loss_p.backward(); opt_p.step()

        with torch.no_grad():
            z_tr = proposer(U_tr, C_tr, T_tr, cardinality=3)
        E_tr = torch.stack([U_tr, C_tr, z_tr], dim=-1)

        opt_v = torch.optim.Adam(verifier.parameters(), lr=3e-3)
        for _ in range(400):
            pred_L, _ = verifier(E_tr, M_tr, T_tr)
            loss_v = torch.nn.functional.mse_loss(pred_L, L_tr)
            opt_v.zero_grad(); loss_v.backward(); opt_v.step()

        def predict(cases):
            U, C, L_all, _, T, M = to_tensors(cases)
            with torch.no_grad():
                z = proposer(U, C, T, cardinality=3)
                E = torch.stack([U, C, z], dim=-1)
                pL, _ = verifier(E, M, T)
            return pL.numpy(), L_all.numpy()

        backend = "PyTorch (SignedMonotoneProposer + DeepSets SubsetValueVerifier)"
    except ImportError:
        def feat_row(ev, A):
            m = np.array([1.0 if r in A else 0.0 for r in roles])
            u = np.array([ev.unary[r] for r in roles])
            c = np.array([ev.relational[r] for r in roles])
            return np.array([1.0, (m * u).mean(), (m * c).mean(), len(A), u.mean(), c.mean()])

        X_tr = np.vstack([feat_row(cs[5], A) for cs in train_cases for A in subsets])
        y_tr = np.array([cs[6][A] for cs in train_cases for A in subsets])
        w_lin, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)

        def predict(cases):
            pL = np.array([[float(feat_row(cs[5], A) @ w_lin) for A in subsets] for cs in cases])
            tL = np.array([[cs[6][A] for A in subsets] for cs in cases])
            return pL, tL

        backend = "NumPy linear fallback (install PyTorch for neural Proposer/Verifier)"

    cal_pL, cal_tL = predict(cal_cases)
    full_idx = subsets.index(full_S)
    cal_pD = cal_pL[:, full_idx:full_idx + 1] - cal_pL
    cal_tD = cal_tL[:, full_idx:full_idx + 1] - cal_tL
    calib = BonferroniCalibrator(alpha=0.10).fit(
        [c[0] for c in cal_cases],
        cal_pL,
        cal_tL,
        cal_pD,
        cal_tD,
        action_cardinalities=[len(A) for A in subsets],
    )

    te_pL, te_tL = predict(test_cases)
    pats, L_exec, L_orac, L_keep, acc, is_harm, hit_harm, is_clean, clean_fd, bades, confs = (
        [], [], [], [], [], [], [], [], [], [], []
    )
    for idx, cs in enumerate(test_cases):
        pat, kind, bad_role, src, ref_img, ev, al = cs
        pred_map = {A: float(te_pL[idx, j]) for j, A in enumerate(subsets)}
        dec = certify_and_select(full_S, pred_map, frozen, calib)
        orac_A, orac_L = executable_oracle(al, frozen)
        if orac_A is None:
            continue

        pats.append(pat)
        L_keep.append(al[full_S])
        L_orac.append(orac_L)
        is_accepted = dec.selected is not None
        acc.append(is_accepted)
        exec_L = al[dec.selected] if is_accepted else al[full_S]
        L_exec.append(exec_L)
        confs.append(-min(dec.upper_loss.values()))

        harmful = (bad_role is not None) and ((al[full_S] - al[full_S - {bad_role}]) > frozen.delta_gain)
        is_harm.append(harmful)
        hit_harm.append(bool(harmful and is_accepted and (bad_role not in dec.selected)))
        is_clean.append(kind == "clean")
        clean_fd.append(bool(kind == "clean" and is_accepted and dec.selected != full_S))

        if bad_role is not None and is_accepted:
            clean_C = full_S - {bad_role}
            img_C = physical_regenerate(G, src, clean_C, target)
            img_hat = physical_regenerate(G, src, dec.selected, target)
            bades.append(compute_bade(img_hat, img_C))
        else:
            bades.append(np.nan)

    summary = evaluate_four_contracts(
        patients=pats,
        executed_losses=L_exec,
        oracle_losses=L_orac,
        keep_all_losses=L_keep,
        accepted_mask=acc,
        is_harmful_case=is_harm,
        dropped_harmful_correctly=hit_harm,
        is_clean_case=is_clean,
        dropped_any_on_clean=clean_fd,
        bade_values=bades,
        confidences=confs,
        n_boot=2000,
    )

    print(f"Backend: {backend}")
    print(f"Calibrated Bonferroni offsets (1-alpha=0.90): q_loss={calib.q_loss:.4f}, q_gain={calib.q_gain:.4f}")
    print(f"Held-out patient evaluation (n={summary['Coverage']['n_patients']} patients):")
    print(f"  Keep-all R_act : {summary['keep_all_R_act']['mean']:.4f} 95% CI {summary['keep_all_R_act']['ci95']}")
    print(f"  QCSI R_act     : {summary['R_act']['mean']:.4f} 95% CI {summary['R_act']['ci95']}")
    print(f"  Oracle recovery: {summary['oracle_margin_recovery']:.4f}")
    print(f"  HarmRec        : {summary['HarmRec']['mean']:.4f} 95% CI {summary['HarmRec']['ci95']}")
    print(f"  CleanFD        : {summary['CleanFD']['mean']:.4f} 95% CI {summary['CleanFD']['ci95']}")
    print(f"  D_BADE         : {summary['D_BADE']['mean']:.4f} 95% CI {summary['D_BADE']['ci95']}")
    print(f"  Coverage       : {summary['Coverage']['mean']:.4f} 95% CI {summary['Coverage']['ci95']}")
    print(f"  AURC           : {summary['AURC']:.4f}")


if __name__ == "__main__":
    main()
