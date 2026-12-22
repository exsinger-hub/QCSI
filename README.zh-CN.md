<div align="center">

<h1>To Keep or to Drop?<br>Quality-Conditional Set Intervention for Multimodal Generation</h1>

<h3><i>可靠性并非单个输入源的固有属性，而是由源集合、目标模态、物理干预动作与执行生成器共同决定的反事实效用。</i></h3>

<p>
<b>Feng Yuan</b><sup>1,2*</sup>, <b>Dingdu Hu</b><sup>1,2*</sup>, <b>Xi Xuan</b><sup>3,4</sup>, <b>Menglei Hua</b><sup>5</sup>, <b>Lanfeng Wang</b><sup>6</sup>,<br>
<b>Haoyue Li</b><sup>1,2</sup>, <b>Guoping Luo</b><sup>7</sup>, <b>Yuehua Ye</b><sup>8</sup>, <b>Xin Gao</b><sup>2&dagger;</sup>
</p>

<p>
<sub>
<sup>1</sup>中国科学技术大学生物医学工程学院（苏州） &nbsp;&middot;&nbsp;
<sup>2</sup>中国科学院苏州生物医学工程技术研究所<br>
<sup>3</sup>东芬兰大学计算机学院 &nbsp;&middot;&nbsp;
<sup>4</sup>伊利诺伊大学厄巴纳-香槟分校贝克曼高等科学技术研究所<br>
<sup>5</sup>哈尔滨医科大学医工交叉学院 &nbsp;&middot;&nbsp;
<sup>6</sup>清华大学深圳国际研究生院<br>
<sup>7</sup>英属哥伦比亚大学计算机科学系 &nbsp;&middot;&nbsp;
<sup>8</sup>中山大学附属第三医院<br>
<sup>*</sup>共同第一作者 &nbsp;&middot;&nbsp; <sup>&dagger;</sup>通讯作者 &nbsp;&middot;&nbsp; 联系邮箱：<code>yuanfeng2317@mail.ustc.edu.cn</code>
</sub>
</p>

<p>
<a href="https://arxiv.org/abs/2612.07968"><img src="https://img.shields.io/badge/arXiv-2612.07968-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
<img src="https://img.shields.io/badge/Venue-AAAI%202027-26466D" alt="AAAI 2027">
<img src="https://img.shields.io/badge/Python-3.10%2B-2E6DA4?logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="License">
</p>

<p><a href="README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b></p>

<img src="docs/assets/qcsi_overview.png" width="100%" alt="QCSI 总览图">

</div>

<br>

## ✨ 项目简介

集合条件多模态生成器从无序可用源集合中合成目标模态（如缺失序列脑 MRI 合成、SAR–光学遥感去云）。然而，可用并不意味着有益：空间配准错位可能导致病灶边界偏移，云层遮挡可能引入伪结构；反之，看似受损的源往往仍承载着关键解剖或几何信息。

本文提出 **质量条件集合干预（Quality-Conditional Set Intervention, QCSI）**，在四元组 `(源集合, 目标, 动作, 生成器)` 上联合定义源可靠性：
1. **反事实可执行效用**：通过生成器的合法子集接口物理删除源 $i$ 并重新生成所实现的有符号保真度变化 $U_i^t(S) = L_S - L_{S\setminus\{i\}}$；
2. **绝对输出可行性认证**：在整个非空保留子集格 $\mathcal{P}_+(S)$ 上进行同时 Bonferroni 联合置信区间认证（名义覆盖率 $1{-}\alpha = 0.90$），将相对收益与绝对安全解耦；优先执行损失上界最低的认证有益子集，无有益删源时回退至认证全保留（Keep-all），无任何子集满足安全护栏时主动**拒识（Abstain）**。

整个框架由**四项可证伪契约**检验：有害源删除（Deletion）、干净源保留（Retention）、增删等价性（BADE）以及选择性生成风险控制（Selective Risk）。

---

## 🔍 核心模块

<table>
<tr>
<td width="55%" align="center" valign="middle">
  <img src="docs/assets/qcsi_vipr.png" width="100%" alt="VIPR 训练框架"><br>
  <sub><b>VIPR 训练。</b>仅在 MRI 训练阶段利用冻结 BiomedCLIP 图像编码器与文本原型进行 InfoNCE（&tau;=0.07）对齐以监督 <i>P</i><sub>&psi;</sub> 和 <i>G</i><sub>&theta;</sub>，不改变 QCSI 推理流程。</sub>
</td>
<td width="45%" align="center" valign="middle">
  <img src="docs/assets/qcsi_radar.png" width="94%" alt="四契约评测框架"><br>
  <sub><b>四契约评测框架。</b>在患者/ROI 独立统计单元上统一评估动作遗憾、有害源召回、BADE、干净保留与选择性覆盖率。</sub>
</td>
</tr>
</table>

- **集合条件 MRI 生成器（`qcsi/generator.py`）**：`HeMISFiLMUNet` 将 256×256 切片编码至 $256\times64\times64$ 特征网格，经 HeMIS 均值/方差聚合（同时支持硬删除子集掩膜与公式 12 软权重）并由目标条件 FiLM-UNet 解码任意合法子集。
- **双通道逐源证据（`qcsi/evidence.py`）**：结合标准化一元统计 $u_i$ 与基于单源生成的目标空间关系分歧 $c_i^t$（依据 Proposition 1，在 $K=2$ 时自动禁用 $c_i^t$）。
- **符号单调提议器与置换不变子集验证器（`qcsi/models.py`）**：直接对非空子集格 $\mathcal{P}_+(S)$ 预测原始可执行损失与护栏指标。
- **同时 Bonferroni 认证与物理重生成（`qcsi/certification.py`, `qcsi/execution.py`）**：执行公式 (11) 认证决策，支持与公式 (12) Matched-Soft HeMIS 对比器对照。
- **训练期 VIPR 正则器（`qcsi/vipr.py`）**：InfoNCE（$\tau=0.07$）跨模态一致性对齐，不改变推理阶段。

---

## 🚀 快速开始

```bash
git clone https://github.com/exsinger-hub/QCSI.git && cd QCSI
pip install -e ".[dev]"                # 安装核心库（NumPy/SciPy）与测试依赖
pip install -e ".[torch,dev]"          # 可选：安装 PyTorch 以启用神经 Proposer/Verifier/VIPR
pytest tests                           # 运行单元测试（tests/test_qcsi.py）
python examples/qcsi_demo.py           # 运行无数据集依赖的 QCSI 端到端演示
```

---

## 📌 引用（Citation）

如果本论文或代码对你的研究有帮助，请引用我们的论文（[arXiv:2612.07968](https://arxiv.org/abs/2612.07968)）：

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

## 📄 开源协议

代码采用 [MIT License](LICENSE) 开源。
