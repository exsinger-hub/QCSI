<div align="center">

<h1>To Keep or to Drop?<br>Quality-Conditional Set Intervention for Multimodal Generation</h1>

<h3><i>Reliability is not a property of an isolated source — it is a counterfactual decision governed jointly by the source set, target, action, and generator.</i></h3>

<p>
<b>Feng Yuan</b><sup>1,2*</sup>, <b>Dingdu Hu</b><sup>1,2*</sup>, <b>Xi Xuan</b><sup>3,4</sup>, <b>Menglei Hua</b><sup>5</sup>, <b>Lanfeng Wang</b><sup>6</sup>,<br>
<b>Haoyue Li</b><sup>1,2</sup>, <b>Guoping Luo</b><sup>7</sup>, <b>Yuehua Ye</b><sup>8</sup>, <b>Xin Gao</b><sup>2&dagger;</sup>
</p>

<p>
<sub>
<sup>1</sup>School of Biomedical Engineering (Suzhou), Division of Life Science and Medicine, University of Science and Technology of China, Hefei, China<br>
<sup>2</sup>Suzhou Institute of Biomedical Engineering and Technology, Chinese Academy of Sciences, Suzhou, China<br>
<sup>3</sup>School of Computing, University of Eastern Finland, Finland &nbsp;&middot;&nbsp;
<sup>4</sup>Beckman Institute for Advanced Science and Technology, University of Illinois Urbana-Champaign, USA<br>
<sup>5</sup>School of Interdisciplinary Medicine and Engineering, Harbin Medical University, Harbin, China &nbsp;&middot;&nbsp;
<sup>6</sup>Tsinghua University, Shenzhen International Graduate School, Shenzhen, China<br>
<sup>7</sup>Department of Computer Science, University of British Columbia, Vancouver, Canada &nbsp;&middot;&nbsp;
<sup>8</sup>The Third Affiliated Hospital of Sun Yat-sen University, Guangzhou, China<br>
<sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding author &nbsp;&middot;&nbsp; Contact: <code>yuanfeng2317@mail.ustc.edu.cn</code>
</sub>
</p>

<p>
<a href="https://arxiv.org/abs/2612.07968"><img src="https://img.shields.io/badge/arXiv-2612.07968-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
<img src="https://img.shields.io/badge/Venue-AAAI%202027-26466D" alt="AAAI 2027">
<img src="https://img.shields.io/badge/Python-3.10%2B-2E6DA4?logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="License">
</p>

<p><b>English</b> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a></p>

<img src="docs/assets/qcsi_overview.png" width="100%" alt="QCSI Overview">

</div>

<br>

## ✨ Overview

Set-conditioned multimodal generators predict a target modality from an unordered subset of available inputs—such as missing-sequence brain MRI synthesis or SAR–optical cloud removal. However, accepting any available subset does not guarantee that every present source helps the output: spatial misregistration can displace a lesion boundary, while cloud cover can inject false structure. Conversely, a visibly corrupted input may still anchor anatomy or global geometry.

We introduce **Quality-Conditional Set Intervention (QCSI)**, which operationalizes source reliability jointly over the tuple `(source set, target, action, generator)` as:
1. **Counterfactual executable utility** — the signed fidelity change $U_i^t(S) = L_S - L_{S\setminus\{i\}}$ realized by physically deleting source $i$ and regenerating through the generator's subset interface; and
2. **Absolute output feasibility** — simultaneous Bonferroni certification ($1{-}\alpha = 0.90$) across all nonempty retained subsets $\mathcal{P}_+(S)$, decoupling relative gain from absolute safety so the policy executes the certified beneficial subset minimizing the upper loss bound, falls back to certified keep-all when no drop is beneficial, or **abstains** when no subset qualifies.

The formulation is made falsifiable through **four contracts**:
- **Harmful-source deletion** — realize feasible gain when leave-one-out utility $U_b^t(S) > \delta_{\mathrm{gain}}$.
- **Clean-source retention** — clean source addition remains non-inferior and rarely dropped.
- **Addition–deletion equivalence (BADE)** — adding then physically dropping a harmful source matches never adding it.
- **Selective generation** — lower retained risk $\mathcal{R}$ at matched coverage $\mathcal{C}$ under a common refusal cost.

---

## 🔍 Method Overview

<table>
<tr>
<td width="55%" align="center" valign="middle">
  <img src="docs/assets/qcsi_vipr.png" width="100%" alt="VIPR Training"><br>
  <sub><b>VIPR training.</b> MRI-only, training-only InfoNCE (&tau; = 0.07) aligns synthesized 2-D slices with frozen BiomedCLIP image and MRI-text prototypes to supervise <i>P</i><sub>&psi;</sub> and <i>G</i><sub>&theta;</sub>, leaving the QCSI inference procedure unchanged.</sub>
</td>
<td width="45%" align="center" valign="middle">
  <img src="docs/assets/qcsi_radar.png" width="94%" alt="Unified Quantitative Evidence"><br>
  <sub><b>Four-contract evaluation framework.</b> Evaluates dual-channel evidence, action regret, harmful-source recall, BADE, clean retention, and selective coverage under patient/ROI-unit bootstrap inference.</sub>
</td>
</tr>
</table>

### Key Components of QCSI
- **Set-conditioned MRI generator (`qcsi/generator.py`)**: `HeMISFiLMUNet` maps each 256×256 slice to $f_i \in \mathbb{R}^{256\times 64\times 64}$, aggregates retained sources via HeMIS mean/variance pooling (supporting both exact physical deletion and Eq. 12 matched-soft weights), and decodes arbitrary legal subsets through a target-conditioned FiLM-UNet.
- **Dual-channel per-source evidence (`qcsi/evidence.py`)**: combines standardized unary statistics $u_i$ (gradient energy, foreground quantiles, coverage) with target-space relational disagreement $c_i^t$ derived from singleton generator outputs $p_i^t = G(X_{\{i\}}, t)$. Per **Proposition 1**, symmetric $K=2$ disagreement cannot identify which source to drop without unary cues, so $c_i^t$ is active at $K=3$ and disabled at $K=2$.
- **Signed-monotone proposer & permutation-invariant lattice verifier (`qcsi/models.py`)**: scores every canonical nonempty subset $A \in \mathcal{P}_+(S)$ directly against generator-executed raw losses $L_A$ and structural guardrails.
- **Simultaneous Bonferroni certification & physical regeneration (`qcsi/certification.py`, `qcsi/execution.py`)**: selects the certified beneficial subset minimizing the upper loss bound ($U_A \le \gamma_t$, $U_A \le \tau_{|A|,t}$, $U_{m,A}^g \le \gamma_{m,t}$, $B_A > \delta_{\mathrm{gain}}$) and removes dropped computational paths during final regeneration, falls back to certified keep-all when no drop is beneficial, or **abstains** otherwise.
- **Training-only VIPR regularizer (`qcsi/vipr.py`)**: InfoNCE ($\tau=0.07$) alignment via a trainable $\ell_2$-normalized projection $P_\psi$ without modifying inference.

---

## 🚀 Getting Started

```bash
git clone https://github.com/exsinger-hub/QCSI.git && cd QCSI
pip install -e ".[dev]"                # core NumPy/SciPy package + pytest
pip install -e ".[torch,dev]"          # optional: include PyTorch for neural Proposer/Verifier/VIPR
pytest tests                           # run unit tests (tests/test_qcsi.py)
python examples/qcsi_demo.py           # end-to-end demo (dual-channel evidence, Bonferroni certification, four contracts)
```

### Wrap Your Own Set-Conditioned Generator

Any callable `G(sources, target) -> image` mapping retained role names to 2-D arrays in `[0, 1]` works directly with `qcsi`:

```python
import qcsi

# 1. Extract dual-channel evidence (u_i and MAD-standardized c_i^t; auto-disabled at K=2)
ev = qcsi.extract_dual_channel_evidence(G, observed, target="t2w", unary_refs=unary_refs, relational_ref=rel_ref)

# 2. Certify and select retained subset under simultaneous Bonferroni bounds (Eq. 11)
decision = qcsi.certify_and_select(frozenset(observed), pred_losses, frozen_thresholds, calib_thresholds)

# 3. Physically regenerate from the certified subset (or abstain when decision.selected is None)
if decision.selected is not None:
    output = qcsi.physical_regenerate(G, observed, decision.selected, target="t2w")
```

---

## 📁 Repository Structure

```text
QCSI
├── qcsi/                         self-contained QCSI package (Eqs. 1–13 & Fig. 2)
│   ├── lattice.py                executable nonempty subset lattice P_+(S) & action_losses
│   ├── metrics.py                Gaussian-window SSIM, PSNR & SSIM loss
│   ├── evidence.py               dual-channel evidence u_i & MAD-standardized c_i^t (Prop. 1)
│   ├── generator.py              HeMIS + target-conditioned FiLM-UNet set generator (256x256 -> 64x64 grid)
│   ├── models.py                 SignedMonotoneProposer, DeepSets SubsetValueVerifier & HeMIS matched-soft
│   ├── certification.py          frozen clean thresholds, simultaneous Bonferroni calibration, Eq. (11) & oracle
│   ├── execution.py              physical deletion & regeneration vs. matched-soft comparator (Eq. 12)
│   ├── contracts.py              four-contract evaluation (R_act, HarmRec, CleanFD, D_BADE, Coverage, AURC)
│   ├── stats.py                  patient/ROI-unit percentile bootstrap & AUROC
│   ├── vipr.py                   MRI-only training-only InfoNCE regularizer (VIPR, tau = 0.07)
│   ├── corruptions.py            synthetic MRI corruption families
│   └── toy.py                    analytic set-conditioned toy generator for zero-data demos/CI
├── examples/
│   └── qcsi_demo.py              end-to-end runnable QCSI demo
├── tests/
│   └── test_qcsi.py              unit test suite (NumPy/SciPy + PyTorch)
└── docs/assets/                  overview, VIPR, and framework figures
```

---

## 📌 Citation

If you find this paper or codebase useful in your research, please cite our paper ([arXiv:2612.07968](https://arxiv.org/abs/2612.07968)):

```bibtex
@misc{yuan2026dropqualityconditionalsetintervention,
  title         = {To Keep or to Drop? Quality-Conditional Set Intervention for Multimodal Generation},
  author        = {Feng Yuan and Dingdu Hu and Xi Xuan and Menglei Hua and Lanfeng Wang and Haoyue Li and Guoping Luo and Yuehua Ye and Xin Gao},
  year          = {2026},
  eprint        = {2612.07968},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.07968}
}
```

## 📄 License

Code is released under the [MIT License](LICENSE).
