# Per-case arrays for the matched policy comparison

These are the inputs of `python -m reproduce.lso_policies` (paper Table 4 and the related supplementary policy tables). There is one row per singly corrupted case with K = 3 available sources, on 224 held-out BraTS 2023 patients.

| File | Cases | Testbed |
|---|---:|---|
| `mria_arrays.npz` | 153,216 | MRI-A, seeds 21/22/23 pooled; six families × severities |
| `codebrain_arrays.npz` | 14,336 | CodeBrain, position 0; five families × severities |

| Key | Shape | Meaning |
|---|---|---|
| `patient` | (n,) | BraTS subject id, e.g. `BraTS-MEN-01226-000`; the cohort (MEN/MET) is the second field |
| `family`, `severity` | (n,) | corruption family and normalized severity (1 = strongest) |
| `target` | (n,) | target contrast (the fourth, unavailable role) |
| `source` | (n, 3) | available source roles, sorted by name; all per-source arrays use this column order |
| `designated` | (n, 3) | True for the corrupted source |
| `utility` | (n, 3) | U_i: brain-SSIM gain of deleting source i, measured against the target |
| `lso` | (n, 3) | LSO estimate Û_i (target-free); equals the median over `effects[..., j]` |
| `effects` | (n, 3, 4) | pseudo-target effects D_ij in brain SSIM, columns `t1c, t1n, t2f, t2w`; NaN where j is i or unavailable |
| `effects_whole` | (n, 3, 4) | same on the whole image |
| `features` | (n, 3, 2) | input-only evidence per source: [unary score, relational disagreement] |
| `fold` | (n,) | outer patient fold 0–4 (seeded shuffle of patient ids, seed 2027) |
| `key` | (n,) | unique case key `[seed, case_id, family, severity]` |

```python
import numpy as np
a = dict(np.load("data/percase/mria_arrays.npz"))
print(a["utility"][a["designated"]].mean())   # label-informed deletion, row mean
```
