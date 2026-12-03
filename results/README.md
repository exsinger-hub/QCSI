# Results

Summary results behind every number, table and data figure of the paper, as compact JSON/CSV. They contain only
derived statistics keyed by public dataset identifiers; no images. `python -m reproduce.verify_numbers` checks the
paper against these files, and `python -m reproduce.make_figures` plots from them.

| Folder | Content | Paper |
|:--|:--|:--|
| `mria/` | MRI-A interventions over three seeds: endpoints (`endpoints.json`), severity sweep, subset lattice, detection, utility diagnostics | Sec. 4–5 |
| `codebrain/` | CodeBrain endpoints, both input positions | Sec. 4–5 |
| `ixi/` | IXI split, eligible slices, natural and synthetic interventions, detection, site comparisons | Sec. 5 (IXI) |
| `sar/unet/`, `sar/transformer/` | SEN12MS-CR results for both generators: interventions, cloud detection vs. removal, zero-fill, specialists | Sec. 4–5 |
| `sen12mscrts/` | SEN12MS-CR-TS (K = 4): run configuration, validation/test evaluation, per-ROI endpoints, patch fidelity | Supplement |
| `lso_decomposition/` | harm–information decomposition (U = H − V) and LSO evaluation for MRI-A, CodeBrain and IXI | Sec. 5–6, Fig. 4 |
| `policy/` | matched nested policies (Table 4), equal-family and leave-one-family-out controls, calibration, sign diagnostics | Sec. 6, Table 4 |
| `baselines/` | residual and signed-utility baselines on matched cases | Supplement |
| `checkpoints_mixtures/` | checkpoint checks and clean/corrupted mixtures, see below | Supplement |
| `cohort224/` | the 224-patient BraTS cohort: case selection, calibration, original 24/42-patient subsets | Sec. 4, Supplement |
| `review_checks/` | supplementary checks `e1`–`e4`, see below | Supplement |
| `cross_testbed/` | the cross-testbed summary table and its inputs | cross-testbed figure |
| `figures/` | small tables plotted directly by `make_figures` | data figures |

File prefixes in `checkpoints_mixtures/` and `review_checks/`:

| Prefix | Meaning |
|:--|:--|
| `A1_*_original_*` | released checkpoints (MRI-A step 3,000; CodeBrain): matched-noise / SNR cells and latency |
| `A2_*_74000_*`, `A2_*_secondary_*` | MRI-A and IXI continued to the fixed 74,000-step budget and to the validation-selected step |
| `A2_*_validation.json` | validation curves used for checkpoint selection |
| `A7_*` | clean/corrupted mixture calibration of the deletion threshold |
| `A8_results.json` | CodeBrain, corruption at input position 1 |
| `selected_checkpoints/` | evaluation of the selected checkpoints and tail statistics |
| `e1_*` | IXI trained with corruption augmentation |
| `e2_*` | oracle ranking of designated sources |
| `e3_*` | restricted LSO on SEN12MS-CR-TS with cloud-free optical dates as pseudo-targets |
| `e4_*` | CodeBrain position-0 decomposition (Fig. 4) and SAR cloud orientation |

Utilities follow one convention everywhere: U = Q(S∖i) − Q(S), positive when deletion helps; SSIM values are raw
(not ×10³); PSNR is in dB; intervals are 95% percentile intervals from 10,000 patient-cluster (MRI) or ROI-cluster
(SAR) bootstrap draws with seed 2027.
