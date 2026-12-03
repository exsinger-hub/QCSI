# MRI-A and CodeBrain analysis

This directory contains the shared analysis used for the MRI-A and CodeBrain portions of *Recognized Is Not Removable*. MRI-A is a three-source BraTS-style missing-contrast synthesis testbed with six corruption families; CodeBrain is the frozen three-input generator evaluated on bias, ghosting, motion, noise, and resolution. The code computes the harm--information decomposition, target-free LSO scores, input-only evidence, matched thresholded policies, decision-aligned baselines, calibration diagnostics, and the cross-testbed table described in Sections 3, 4, 5, and 6 and the supplement.

The analysis consumes per-case JSONL written by the `experiments.mria` and `experiments.codebrain` steps. It does not download data or run a generator. Put the two tables at the paths in `configs/default.yaml`, or pass a config with `inputs.mria` and `inputs.codebrain` pointing to existing files. Outputs are written below the configured `out` directory (the default is `experiments/analysis/outputs`).

## Input contract

Each non-empty line is one JSON object. The writers in `experiments/mria` and `experiments/codebrain` use `schema: "lso-case-v1"`; rows without that field are read as `m1-lso-v1`. Unknown top-level fields are rejected. Required fields are:

| Field | Type and meaning |
| --- | --- |
| `case_id` | string unique for one patient/slice/seed/corruption/severity case |
| `subject_id` | string patient identifier; all repeated slices and seeds share it |
| `family` | corruption family name (`bias`, `motion`, `noise`, etc.) |
| `severity` | finite number; the original grids use 0.25, 0.5, 0.75, and 1.0 |
| `target` | target role/modality (`target_modality` is accepted as an alias) |
| `sources` | ordered list of at least two unique source role names |
| `designated_source` | source corrupted by construction |
| `utility` | object `{source: metric_bundle}`; `ssim_brain` is the policy metric and is `Q(S\\{i})-Q(S)` |
| `lso` | object `{source: metric_bundle}` containing the stored median `D_ij` score |
| `pseudo_effects` | object `{source: {pseudo_target: metric_bundle}}` containing every target-free `D_ij` |
| `evidence` | object `{source: {unary: number, relational: number}}`; optional raw unary feature names are accepted inside the object |

Metric bundles use `ssim_brain`, `psnr_brain`, `ssim_whole`, and `psnr_whole` (CodeBrain's `masked_ssim`/`masked_psnr` aliases are accepted). The following top-level fields are optional and are used when present: `seed`, `position`, `cohort`, `condition` (`clean` or `corrupt`), `clean_full`, `clean`, `keep`, `drop`, `lattice`, `decomposition`, `residuals`/`reconstruction_residuals`, `inputs`, `unary_features`, `empty_all_zero_reference`, `target_access_for_estimator`, and `pseudo_mask`. MRI-A decomposition uses `clean_full` plus the `lattice` quality bundles; CodeBrain can provide `clean`, `keep`, and `drop`. A compact `decomposition[source]` object with scalar `H`, `V`, and `U` is equivalent. Reconstruction residuals are `{source: {self: number, other: number}}` and are only needed for the two residual baselines. `inputs` is an inline finite numeric array, intended for small reruns; normal runs store the already computed evidence scores.

## Main policy table (fast, exact)

```bash
python -m experiments.analysis.build_arrays --input mria_lso_seed_21.jsonl mria_lso_seed_22.jsonl mria_lso_seed_23.jsonl --out arrays/mria_arrays.npz
python -m experiments.analysis.build_arrays --input codebrain_lso_position0.jsonl --out arrays/codebrain_arrays.npz
python -m reproduce.lso_policies --data arrays
```

`build_arrays` turns the per-case LSO outputs of `experiments/mria` and `experiments/codebrain` into exactly the arrays shipped in `data/percase/`; `reproduce.lso_policies` then recomputes Table 4 with intervals and compares it with `results/policy/` (about a minute on a laptop). The full `policies` step below gives the same table together with per-target and per-family breakdowns and the bootstrap action rows used by the other steps.

## Running the analysis

Install Python 3.10 or newer with `numpy`, `scipy`, `scikit-learn`, `pyyaml`, and `pytest` (PyTorch is only needed by the upstream MRI-A/CodeBrain inference steps). From the repository root:

```bash
python -m experiments.analysis.evidence --config experiments/analysis/configs/default.yaml --model both
python -m experiments.analysis.decomposition --config experiments/analysis/configs/default.yaml --model both
python -m experiments.analysis.lso --config experiments/analysis/configs/default.yaml --model both
python -m experiments.analysis.policies --config experiments/analysis/configs/default.yaml --model both
python -m experiments.analysis.baselines --config experiments/analysis/configs/default.yaml --model both
python -m experiments.analysis.calibration --config experiments/analysis/configs/default.yaml --model both
python -m experiments.analysis.diagnostics --config experiments/analysis/configs/default.yaml --model both
python -m experiments.analysis.cross_testbed --config experiments/analysis/configs/default.yaml
```

`run_all.sh` contains the same order. Every command accepts `--data-root`, `--out`, and `--device`; no host, user, GPU, checkpoint, or conda path is embedded in the code. The default analysis settings are the paper settings: `delta=0.002`, five patient-grouped folds, a 401-point `[-1,1]` threshold grid plus both infinities, and 10,000 MEN/MET-stratified patient bootstrap draws with seed 2027. The original 224-patient tables took about one minute for decomposition and several minutes for nested policies and diagnostics on a multi-core CPU; the smoke table completes in seconds.

## Outputs and paper bindings

The JSON objects keep the key structure of the files under `results/`; the last column names the file to compare against.

| Step | Output file | Paper table/figure | Reference in `results/` |
| --- | --- | --- | --- |
| evidence | `policy/{model}_evidence.json` | Sec. 4 evidence, Fig. 3 | inputs to `policy/*_nested_policies.json` |
| decomposition | `lso_decomposition/{model}_decomposition.json` and `policy/{model}_decomposition_stratified.json` | Supplement decomposition | `lso_decomposition/mria_decomposition.json`, `lso_decomposition/codebrain_decomposition.json` |
| LSO | `lso_decomposition/{model}_lso_evaluation.json` | Sec. 6, supplement LSO families | `lso_decomposition/mria_lso_evaluation.json`, `lso_decomposition/codebrain_lso_evaluation.json` |
| policies | `policy/{model}_nested_policies.json` | Main policy table (Table 4) | `policy/mria_nested_policies.json`, `policy/codebrain_nested_policies.json` |
| equal-family and leave-one-family-out | `policy/{model}_equal_family.json`, `policy/{model}_leave_one_family_out.json` | Supplement controls | `policy/mria_equal_family.json`, `policy/codebrain_leave_one_family_out.json` |
| baselines | `baselines/{model}_evaluation.json` | Supplement baseline table | `baselines/mria_evaluation.json`, `baselines/codebrain_evaluation.json` |
| calibration | `policy/{model}_calibration_sensitivity.json` | Supplement operating range and calibration | `policy/mria_calibration_sensitivity.json` |
| diagnostics | `policy/{model}_sign_diagnostics.json` and `lso_decomposition/{model}_correlation_ci.json` | Supplement sign/Spearman checks | `policy/mria_sign_diagnostics.json`, `policy/codebrain_sign_diagnostics.json` |
| cross-testbed | `cross_testbed/cross_testbed.json` | Main cross-testbed table | `cross_testbed/cross_testbed.json` |


