<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->
<!-- This program is free software, you can redistribute it and/or modify it under the terms and conditions of -->
<!-- CANN Open Software License Agreement Version 2.0 (the "License"). -->
<!-- You should not use this file except in compliance with the License. -->
<!-- THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, -->
<!-- INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. -->
<!-- See LICENSE in the root of the software repository for the full text of the License. -->

# 生命科学模型清单

本清单收录本仓 `models/` 与 [AI4Science 社区](https://gitcode.com/AI4Science) 生命科学相关的模型，供模型选型与适配参考。快照日期：2026-12-11。

**框架说明**：AI4Science 社区模型（[LifeScience 学科仓](https://gitcode.com/AI4Science/LifeScience) `PyTorch/` 目录下 45 个）均为 **PyTorch** 框架（torch_npu / PyG 昇腾适配）；本仓模型框架见各模型 README。

## 本仓模型

| 模型 | 任务 | 框架 | 路径 |
| --- | --- | --- | --- |
| rfantibody | 抗体从头设计流水线（RFdiffusion + ProteinMPNN + AlphaFold3） | MindSpore | [models/rfantibody](rfantibody) |

## AI4Science 社区模型（PyTorch，昇腾适配）

以下模型位于 [AI4Science/LifeScience](https://gitcode.com/AI4Science/LifeScience) 的 `PyTorch/` 目录，链接均指向对应模型目录。

### 蛋白质 / 复合物结构预测与对接

| 模型 | 任务 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- |
| OpenFold | AlphaFold2 结构预测训练框架 | — | [PyTorch/OpenFold](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/OpenFold) |
| ESMFold2 | ESM 驱动的全原子结构预测 | Chan Zuckerberg Biohub | [PyTorch/ESMFold2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ESMFold2) |
| Protenix | 生物分子复合物结构与亲和力预测 | 字节跳动（Seed） | [PyTorch/Protenix](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Protenix) |
| Boltz-2 | 结构与结合亲和力联合预测 | MIT | [PyTorch/Boltz-2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Boltz-2) |
| TorchFold | 蛋白质结构预测（ESM 折叠模型） | 昌平实验室 | [PyTorch/TorchFold](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/TorchFold) |
| DiffDock | 分子-蛋白对接（扩散模型） | MIT | [PyTorch/DiffDock](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/DiffDock) |
| OpenDDE | 全原子共折叠结构预测（蛋白 / 核酸 / 配体复合物，AF3 家族） | Aureka AI Research | [PyTorch/OpenDDE](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/OpenDDE) |

### 蛋白质从头设计（扩散 / flow-matching）

| 模型 | 任务 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- |
| RFdiffusion（rfdiffusion） | SE(3) 扩散蛋白质从头设计 | Baker Lab（华盛顿大学） | [PyTorch/rfdiffusion](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/rfdiffusion) |
| RFdiffusion_pyg | RFdiffusion 的 PyG 后端 910B 适配 | Baker Lab（华盛顿大学） | [PyTorch/RFdiffusion_pyg](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFdiffusion_pyg) |
| RFdiffusion2 | RFdiffusion 新版本（建设中） | — | [PyTorch/RFdiffusion2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFdiffusion2) |
| RFD1 | RFdiffusion NPU 迁移工程 | — | [PyTorch/RFD1](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFD1) |
| RFD3 | RFdiffusion3 蛋白质设计 | — | [PyTorch/RFD3](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFD3) |
| RFD4-Proteina | flow-matching 蛋白质结构设计 | Baker Lab × NVIDIA | [PyTorch/RFD4-Proteina](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFD4-Proteina) |
| RFantibody | 抗体从头设计流水线（PyTorch 版） | Baker Lab（华盛顿大学） | [PyTorch/RFantibody](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFantibody) |

### 蛋白质逆折叠（骨架 → 序列设计）

| 模型 | 任务 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- |
| ProteinMPNN | 蛋白质逆折叠序列设计 | Baker Lab（华盛顿大学） | [PyTorch/ProteinMPNN](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ProteinMPNN) |
| LigandMPNN | 带配体上下文的逆折叠 | Baker Lab（华盛顿大学） | [PyTorch/LigandMPNN](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/LigandMPNN) |
| ThermoMPNN | 热稳定性感知的逆折叠 | — | [PyTorch/ThermoMPNN](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ThermoMPNN) |
| ESMIF1 | ESM 逆折叠（结构 → 序列） | Meta AI | [PyTorch/ESMIF1](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ESMIF1) |
| ProDESIGN-LE | 逆折叠序列设计 | — | [PyTorch/ProDESIGN-LE](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ProDESIGN-LE) |

### 蛋白质语言模型与表征

| 模型 | 任务 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- |
| ProtTrans | ProtBERT / ProtT5 蛋白语言模型族 | Rost 实验室（TUM） | [PyTorch/ProtTrans](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ProtTrans) |
| HEAD | 蛋白质表征模型 | — | [PyTorch/HEAD](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/HEAD) |
| GeoPPI | 蛋白-蛋白结合突变效应（ΔΔG）预测 | — | [PyTorch/GeoPPI](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/GeoPPI) |

### 分子与药物发现

| 模型 | 任务 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- |
| ADMET-AI | ADMET 成药性质预测 | — | [PyTorch/ADMET-AI](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ADMET-AI) |
| AttentiveFP | 分子图注意力网络 | — | [PyTorch/AttentiveFP](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/AttentiveFP) |
| Chemprop | D-MPNN 分子性质预测 | MIT | [PyTorch/Chemprop](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Chemprop) |
| DeepPurpose | 药物-靶标结合亲和力预测 | Harvard | [PyTorch/DeepPurpose](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/DeepPurpose) |
| DeepSP | 分子性质预测 | — | [PyTorch/DeepSP](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/DeepSP) |
| DrugCLIP | 药物-靶点 CLIP 式检索 | — | [PyTorch/DrugCLIP](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/DrugCLIP) |
| MiniMol | 小分子基础模型 | — | [PyTorch/MiniMol](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/MiniMol) |
| MolMapNet-D | MolMap 分子表征 | — | [PyTorch/MolMapNet-D](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/MolMapNet-D) |
| RAScore | 分子合成可行性打分 | — | [PyTorch/RAScore](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RAScore) |
| ZairaChem | 化学性质预测流水线 | — | [PyTorch/ZairaChem](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ZairaChem) |
| AIMNet2 | 分子相互作用势网络 | — | [PyTorch/AIMNet2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/AIMNet2) |
| AE-PocketMiner | 隐秘结合口袋预测（GVP-GNN） | — | [PyTorch/AE-PocketMiner](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/AE-PocketMiner) |
| PocketXMol | 口袋分子生成与优化 | 清华大学 | [PyTorch/PocketXMol](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/PocketXMol) |
| Token-Mol | 分子 token 化生成 | — | [PyTorch/Token-Mol](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Token-Mol) |
| Boltzgen | 结构生成模型 | — | [PyTorch/Boltzgen](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Boltzgen) |
| REINVENT4 | 分子生成强化学习 | AstraZeneca | [PyTorch/REINVENT4](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/REINVENT4) |
| MolScribe | 分子图像识别（图 → 结构） | — | [PyTorch/MolScribe](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/MolScribe) |

### 化学反应与逆合成

| 模型 | 任务 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- |
| EditRetro | 单步逆合成（LevT 编辑式解码，Nature Communications 2024） | — | [PyTorch/EditRetro](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/EditRetro) |
| LocalRetro | 局部反应模板逆合成 | — | [PyTorch/LocalRetro](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/LocalRetro) |

### 基因组 / 单细胞 / 免疫

| 模型 | 任务 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- |
| EVO2 | 基因组基础模型 | Arc Institute | [PyTorch/EVO2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/EVO2) |
| Geneformer | 单细胞基因网络基础模型 | Broad Institute | [PyTorch/Geneformer](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Geneformer) |
| MHCflurry | MHC-I 肽呈递预测 | — | [PyTorch/MHCflurry](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/MHCflurry) |

### 通用视觉（实验图像类任务）

| 模型 | 任务 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- |
| U2Net | 显著目标检测 / 人像生成 | — | [PyTorch/U2Net](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/U2Net) |

## AI4Science 社区其他生命科学模型仓

社区顶层独立模型仓（非 LifeScience 学科仓目录）：

| 仓 | 任务 | 框架 | 组织 / 来源 | 链接 |
| --- | --- | --- | --- | --- |
| Mingchenchen | TorchX 蛋白质折叠（昇腾 NPU 实现） | PyTorch | 昌平实验室 | [AI4Science/Mingchenchen](https://gitcode.com/AI4Science/Mingchenchen) |
| DeepFRI_Pytorch | 蛋白质功能注释（CNN / GNN-LM） | PyTorch | Flatiron Institute | [AI4Science/DeepFRI_Pytorch](https://gitcode.com/AI4Science/DeepFRI_Pytorch) |
| ProteinNova | 蛋白质设计语言模型 | PyTorch | — | [AI4Science/ProteinNova](https://gitcode.com/AI4Science/ProteinNova) |
| RiceFM | 单细胞基础模型 | PyTorch | — | [AI4Science/RiceFM](https://gitcode.com/AI4Science/RiceFM) |
| OligoFormer-npu | siRNA 沉默效率预测 | PyTorch | — | [AI4Science/OligoFormer-npu](https://gitcode.com/AI4Science/OligoFormer-npu) |
| ReactGen | 化学反应生成基础模型（正向 / 逆合成 / 溶剂） | PyTorch | — | [AI4Science/ReactGen](https://gitcode.com/AI4Science/ReactGen) |

## 生态与套件仓（非单个模型）

| 仓 | 说明 | 链接 |
| --- | --- | --- |
| LifeScienceSDK | 生命科学昇腾推理加速套件（小分子 / 大分子药物研发、临床试验场景的算子与模型） | [AI4Science/LifeScienceSDK](https://gitcode.com/AI4Science/LifeScienceSDK) |
| deepchem-ascend | DeepChem 昇腾适配（下游代码仓，修改合并回主干） | [AI4Science/deepchem-ascend](https://gitcode.com/AI4Science/deepchem-ascend) |
| dgl-lifesci | DGL-LifeSci 昇腾迁移 | [AI4Science/dgl-lifesci](https://gitcode.com/AI4Science/dgl-lifesci) |
| AscendAI4S | AI4S 典型场景（生物制药、材料化学等）SOTA 模型适配综合仓 | [AI4Science/AscendAI4S](https://gitcode.com/AI4Science/AscendAI4S) |

## 备注

- 组织 / 来源列以模型 README 明示或公开可查信息为准，"—" 表示未在适配文档中标注；
- AI4Science 社区（GitCode 上的 AI4Science 组织，非本仓所属的 CANN SIG）的模型新增与合入规范见[LifeScience 仓 README](https://gitcode.com/AI4Science/LifeScience)：代码入学科仓、权重上魔乐社区（Modelers.cn）、主页同步、学科负责人审核；该流程独立于本仓 `models/` 目录规范；
- 本清单为静态快照，最新目录以 [AI4Science/LifeScience/tree/main/PyTorch](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch) 为准。
