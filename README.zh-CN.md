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

集合条件多模态生成器从无序可用源集合中合成目标模态（如缺失序列脑 MRI 合成、SAR–光学遥感去云）。然而，可用并不意味着有益：空间配准错位可能导致病灶边界偏移，云层遮挡可能引入伪结构；反之，看似受损的源（如轻微模糊的 MRI 或部分含云光学影像）往往仍承载着关键解剖或几何信息。

现有方法通常学习**软权重**（未切断受损源的计算通路）或仅做**伪影识别**（只回答“输入看起来是否受损”，却未回答“将其物理删除后重新生成能否提升目标质量”）。

本文提出 **质量条件集合干预（Quality-Conditional Set Intervention, QCSI）**，在四元组 `(源集合, 目标, 动作, 生成器)` 上联合定义源可靠性：
1. **反事实可执行效用**：通过生成器的合法子集接口物理删除源 $i$ 并重新生成所实现的有符号保真度变化 $U_i^t(S) = L_S - L_{S\setminus\{i\}}$；
2. **绝对输出可行性认证**：在整个非空保留子集格 $\mathcal{P}_+(S)$ 上进行 Bonferroni 联合置信区间认证（名义覆盖率 $1{-}\alpha = 0.90$），将相对收益与绝对安全解耦；优先执行损失上界最低的认证有益子集，无有益删源时回退至认证全保留（Keep-all），无任何子集满足安全护栏时主动**拒识（Abstain）**。

整个框架由**四项可证伪契约**检验：有害源删除（Deletion）、干净源保留（Retention）、增删等价性（BADE）以及选择性生成风险控制（Selective Risk）。

---

## 🔍 核心方法与定量亮点

<table>
<tr>
<td width="55%" align="center" valign="middle">
  <img src="docs/assets/qcsi_vipr.png" width="100%" alt="VIPR 训练框架"><br>
  <sub><b>VIPR 训练。</b>仅在 MRI 训练阶段利用冻结 BiomedCLIP 图像编码器与文本原型进行 InfoNCE（&tau;=0.07）对齐以监督 <i>P</i><sub>&psi;</sub> 和 <i>G</i><sub>&theta;</sub>，不改变 QCSI 推理流程。</sub>
</td>
<td width="45%" align="center" valign="middle">
  <img src="docs/assets/qcsi_radar.png" width="94%" alt="定量证据合图"><br>
  <sub><b>定量证据合图。</b><b>(a)</b> 6 类污染族上关系证据相对一元证据的 &Delta;AUROC 对比（<i>n</i> = 480 患者）；<b>(b)</b> 锁定 90 例患者测试集上的四契约（五项指标）策略对比雷达图，QCSI 与 QCSI+VIPR 在遗憾降幅、有害源召回和 BADE 上全面领先。</sub>
</td>
</tr>
</table>

---

## 📊 核心实验结论（AAAI 2027）

- **Tier 1（多对比度脑 MRI 前提验证，480 例患者）**：标签引导物理删除（Label-informed deletion）平均提升 **+0.0350 SSIM**；关系证据在空间不一致类（Subject swap **+0.4124**、Misregistration **+0.1297** $\Delta$AUROC）占绝对优势，而一元统计在强度/可见度缺陷类（Noise **−0.3677**、Dropout **−0.1641**、Bias **−0.1273**）占优（族均差 **−0.0223**，$p=0.1276$），双通道互补不可或缺。
- **Tier 2（跨生成器与多指标审计，CodeBrain，420 例患者）**：同一伪影标签不能直接决定删除效用——删除 Bias field 会**降低** SSIM（**−0.0051 / −0.0053**）；删除 Noise 虽大幅提高 SSIM（**+0.2293 / +0.2362**），但同时损伤高频保留（**−0.0874**）与病灶边界保真度（**+0.0083**）。
- **Tier 3（锁定 90 例患者策略评测）**：QCSI 将动作遗憾（Action Regret）相比 Keep-all 降低 **73%**（`0.0350 → 0.0095`），相比同容量软衰减（Matched-soft）降低 **51%**（`0.0195 → 0.0095`）；结合训练期 VIPR 后进一步降至 **0.0081**，同时将独立非 CLIP 肿瘤分割指标提升 **+0.022 Dice**。
- **Tier 4（跨成像物理迁移，SEN12MS-CR 真实含云 SAR–光学，$K=2$）**：云检测达到完美精度（AUROC/AUPRC **1.0000 / 1.0000**），但删除含云光学输入反而产生负效应（**−0.0055 SSIM**）；直接冻结迁移的 QCSI 在全部 13 个重云 ROI 上**正确触发拒识（Abstain）**，避免负迁移伤害。

---

## 🚀 快速开始

本仓库包含更新后的完整集合干预代码库、子集格工具、多测试床实验脚本以及 CPU 可复现验证流水线：

```bash
git clone https://github.com/exsinger-hub/QCSI.git && cd QCSI
pip install -e ".[reproduce,dev]"      # 安装核心库与 CPU 复现依赖
pytest tests                           # 运行单元测试
python examples/quickstart.py          # 运行无数据集依赖的玩具集合生成器示例
```

CPU 一键核对与图表复现：
```bash
python -m reproduce.verify_numbers     # 核对 results/ 中的实验指标
python -m reproduce.lso_policies       # 基于 data/percase/ 重算嵌套策略结果
python -m reproduce.make_figures       # 重新生成定量数据图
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

代码采用 [MIT License](LICENSE) 开源；各第三方医学及遥感数据集（BraTS、IXI、SEN12MS-CR、SEN12MS-CR-TS）与基线模型（CodeBrain）遵循其原始许可协议。
