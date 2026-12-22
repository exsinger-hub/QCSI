# `qcsi/` — Quality-Conditional Set Intervention

Self-contained implementation of the **Quality-Conditional Set Intervention (QCSI)** framework
(*To Keep or to Drop? Quality-Conditional Set Intervention for Multimodal Generation*, `arXiv:2612.07968`).

## Module Map

| Paper Component | Module | Description |
| :--- | :--- | :--- |
| Subset lattice & SSIM loss (Eqs. 1–3) | `qcsi/lattice.py`, `qcsi/metrics.py` | Nonempty retained subsets $\mathcal{P}_+(S)$, generator protocol, Gaussian-window SSIM loss |
| Dual-channel evidence (Eqs. 5–6, Prop. 1) | `qcsi/evidence.py` | Standardized unary $u_i$ + MAD-standardized target-space singleton disagreement $c_i^t$ (auto-disabled at $K=2$) |
| HeMIS + FiLM-UNet Set Generator (Sec. 4) | `qcsi/generator.py` | Multi-contrast encoder ($256\times256 \to 256\times64\times64$), HeMIS mean/variance pooling (hard subset mask or Eq. 12 soft weights), target-conditioned FiLM-UNet decoder & `SubsetGenerator` adapter |
| Proposer & Verifier (Eqs. 7–10) | `qcsi/models.py` | `SignedMonotoneProposer` (20 trainable scalars on 4-contrast MRI) & permutation-invariant `SubsetValueVerifier` ($\phi$: 128–64, $\rho$: 256–128–64) |
| Simultaneous Bonferroni Certification (Eqs. 4, 11) | `qcsi/certification.py` | Clean-statistics frozen thresholds ($\gamma_t, \tau_{k,t}, \gamma_{m,t}$), patient-disjoint Bonferroni calibration ($1-\alpha=0.90$), $\mathcal{F}/\mathcal{B}$ selection, fallback, abstention, and executable oracle |
| Physical vs. Matched-Soft Execution (Eq. 12) | `qcsi/execution.py`, `qcsi/models.py` | Physical source deletion & regeneration vs. matched-soft HeMIS weighted $(\mu_w, \sigma_w^2)$ |
| Four Falsifiable Contracts (Eq. 13) | `qcsi/contracts.py`, `qcsi/stats.py` | Action regret $R_{\mathrm{act}}$, oracle-margin recovery, `HarmRec`, `CleanFD`, `D_BADE`, `Coverage`, `RetRisk`, `AURC`, patient-cluster percentile bootstrap |
| VIPR Regularizer (Fig. 2) | `qcsi/vipr.py` | Training-only InfoNCE ($\tau=0.07$) with trainable $\ell_2$-normalized projection $P_\psi$ |
| Corruptions & Analytic Toy Generator | `qcsi/corruptions.py`, `qcsi/toy.py` | Synthetic MRI corruption families and zero-data multi-contrast generator for demos & CI |

## Quick Verification

```bash
pip install -e ".[dev]"
pytest tests
python examples/qcsi_demo.py
```
