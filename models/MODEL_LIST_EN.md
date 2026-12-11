<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->
<!-- This program is free software, you can redistribute it and/or modify it under the terms and conditions of -->
<!-- CANN Open Software License Agreement Version 2.0 (the "License"). -->
<!-- You should not use this file except in compliance with the License. -->
<!-- You should not use this file except in compliance with the License. -->
<!-- THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, -->
<!-- INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. -->
<!-- See LICENSE in the root of the software repository for the full text of the License. -->

# Life Science Model Inventory

This inventory covers the models under `models/` in this repository and the life-science models in the [AI4Science community](https://gitcode.com/AI4Science), for model selection and adaptation reference. Snapshot date: 2026-12-11.

**Framework note**: The AI4Science community models (45 under the `PyTorch/` directory of the [LifeScience repo](https://gitcode.com/AI4Science/LifeScience)) are all **PyTorch** (torch_npu / PyG adapted for Ascend); for the frameworks of models in this repository see each model's README.

## In-repo Models

| Model | Task | Framework | Path |
| --- | --- | --- | --- |
| rfantibody | De novo antibody design pipeline (RFdiffusion + ProteinMPNN + AlphaFold3) | MindSpore | [models/rfantibody](rfantibody) |

## AI4Science Community Models (PyTorch, Ascend-adapted)

The models below live under the `PyTorch/` directory of [AI4Science/LifeScience](https://gitcode.com/AI4Science/LifeScience); each link points to the model directory.

### Protein / Complex Structure Prediction and Docking

| Model | Task | Organization / Source | Link |
| --- | --- | --- | --- |
| OpenFold | AlphaFold2-based structure prediction training framework | — | [PyTorch/OpenFold](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/OpenFold) |
| ESMFold2 | ESM-driven all-atom structure prediction | Chan Zuckerberg Biohub | [PyTorch/ESMFold2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ESMFold2) |
| Protenix | Biomolecular complex structure and affinity prediction | ByteDance (Seed) | [PyTorch/Protenix](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Protenix) |
| Boltz-2 | Joint structure and binding-affinity prediction | MIT | [PyTorch/Boltz-2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Boltz-2) |
| TorchFold | Protein structure prediction (ESM folding model) | Changping Laboratory | [PyTorch/TorchFold](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/TorchFold) |
| DiffDock | Molecule-protein docking (diffusion model) | MIT | [PyTorch/DiffDock](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/DiffDock) |
| OpenDDE | All-atom co-folding structure prediction (protein / nucleic acid / ligand complexes, AF3 family) | Aureka AI Research | [PyTorch/OpenDDE](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/OpenDDE) |

### De Novo Protein Design (Diffusion / Flow-matching)

| Model | Task | Organization / Source | Link |
| --- | --- | --- | --- |
| RFdiffusion (rfdiffusion) | SE(3) diffusion-based de novo protein design | Baker Lab (UW) | [PyTorch/rfdiffusion](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/rfdiffusion) |
| RFdiffusion_pyg | RFdiffusion with PyG backend, 910B adaptation | Baker Lab (UW) | [PyTorch/RFdiffusion_pyg](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFdiffusion_pyg) |
| RFdiffusion2 | New RFdiffusion version (work in progress) | — | [PyTorch/RFdiffusion2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFdiffusion2) |
| RFD1 | RFdiffusion NPU porting project | — | [PyTorch/RFD1](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFD1) |
| RFD3 | RFdiffusion3 protein design | — | [PyTorch/RFD3](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFD3) |
| RFD4-Proteina | Flow-matching protein structure design | Baker Lab × NVIDIA | [PyTorch/RFD4-Proteina](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFD4-Proteina) |
| RFantibody | De novo antibody design pipeline (PyTorch version) | Baker Lab (UW) | [PyTorch/RFantibody](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RFantibody) |

### Inverse Folding (Backbone → Sequence Design)

| Model | Task | Organization / Source | Link |
| --- | --- | --- | --- |
| ProteinMPNN | Inverse folding sequence design | Baker Lab (UW) | [PyTorch/ProteinMPNN](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ProteinMPNN) |
| LigandMPNN | Inverse folding with ligand context | Baker Lab (UW) | [PyTorch/LigandMPNN](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/LigandMPNN) |
| ThermoMPNN | Thermal-stability-aware inverse folding | — | [PyTorch/ThermoMPNN](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ThermoMPNN) |
| ESMIF1 | ESM inverse folding (structure → sequence) | Meta AI | [PyTorch/ESMIF1](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ESMIF1) |
| ProDESIGN-LE | Inverse folding sequence design | — | [PyTorch/ProDESIGN-LE](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ProDESIGN-LE) |

### Protein Language Models and Representations

| Model | Task | Organization / Source | Link |
| --- | --- | --- | --- |
| ProtTrans | ProtBERT / ProtT5 protein language model family | Rost Lab (TUM) | [PyTorch/ProtTrans](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ProtTrans) |
| HEAD | Protein representation model | — | [PyTorch/HEAD](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/HEAD) |
| GeoPPI | Protein-protein binding mutation effect (ΔΔG) prediction | — | [PyTorch/GeoPPI](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/GeoPPI) |

### Molecules and Drug Discovery

| Model | Task | Organization / Source | Link |
| --- | --- | --- | --- |
| ADMET-AI | ADMET property prediction | — | [PyTorch/ADMET-AI](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ADMET-AI) |
| AttentiveFP | Molecular graph attention network | — | [PyTorch/AttentiveFP](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/AttentiveFP) |
| Chemprop | D-MPNN molecular property prediction | MIT | [PyTorch/Chemprop](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Chemprop) |
| DeepPurpose | Drug-target binding affinity prediction | Harvard | [PyTorch/DeepPurpose](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/DeepPurpose) |
| DeepSP | Molecular property prediction | — | [PyTorch/DeepSP](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/DeepSP) |
| DrugCLIP | Drug-target CLIP-style retrieval | — | [PyTorch/DrugCLIP](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/DrugCLIP) |
| MiniMol | Small-molecule foundation model | — | [PyTorch/MiniMol](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/MiniMol) |
| MolMapNet-D | MolMap molecular representation | — | [PyTorch/MolMapNet-D](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/MolMapNet-D) |
| RAScore | Synthetic accessibility scoring | — | [PyTorch/RAScore](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/RAScore) |
| ZairaChem | Chemical property prediction pipeline | — | [PyTorch/ZairaChem](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/ZairaChem) |
| AIMNet2 | Molecular interaction potential network | — | [PyTorch/AIMNet2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/AIMNet2) |
| AE-PocketMiner | Cryptic binding pocket prediction (GVP-GNN) | — | [PyTorch/AE-PocketMiner](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/AE-PocketMiner) |
| PocketXMol | In-pocket molecule generation and optimization | Tsinghua University | [PyTorch/PocketXMol](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/PocketXMol) |
| Token-Mol | Tokenized molecule generation | — | [PyTorch/Token-Mol](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Token-Mol) |
| Boltzgen | Structure generation model | — | [PyTorch/Boltzgen](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Boltzgen) |
| REINVENT4 | Molecular generation with reinforcement learning | AstraZeneca | [PyTorch/REINVENT4](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/REINVENT4) |
| MolScribe | Molecule image recognition (image → structure) | — | [PyTorch/MolScribe](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/MolScribe) |

### Chemical Reactions and Retrosynthesis

| Model | Task | Organization / Source | Link |
| --- | --- | --- | --- |
| EditRetro | Single-step retrosynthesis (LevT-style editing decoder, Nature Communications 2024) | — | [PyTorch/EditRetro](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/EditRetro) |
| LocalRetro | Local reaction-template retrosynthesis | — | [PyTorch/LocalRetro](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/LocalRetro) |

### Genomics / Single-cell / Immunology

| Model | Task | Organization / Source | Link |
| --- | --- | --- | --- |
| EVO2 | Genome foundation model | Arc Institute | [PyTorch/EVO2](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/EVO2) |
| Geneformer | Single-cell gene-network foundation model | Broad Institute | [PyTorch/Geneformer](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/Geneformer) |
| MHCflurry | MHC-I peptide presentation prediction | — | [PyTorch/MHCflurry](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/MHCflurry) |

### General Vision (experiment-image tasks)

| Model | Task | Organization / Source | Link |
| --- | --- | --- | --- |
| U2Net | Salient object detection / portrait generation | — | [PyTorch/U2Net](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch/U2Net) |

## Other Life Science Model Repos in the AI4Science Community

Standalone model repos at the community top level (outside the LifeScience discipline repo directory):

| Repo | Task | Framework | Organization / Source | Link |
| --- | --- | --- | --- | --- |
| Mingchenchen | TorchX protein folding (Ascend NPU implementation) | PyTorch | Changping Laboratory | [AI4Science/Mingchenchen](https://gitcode.com/AI4Science/Mingchenchen) |
| DeepFRI_Pytorch | Protein function annotation (CNN / GNN-LM) | PyTorch | Flatiron Institute | [AI4Science/DeepFRI_Pytorch](https://gitcode.com/AI4Science/DeepFRI_Pytorch) |
| ProteinNova | Protein design language model | PyTorch | — | [AI4Science/ProteinNova](https://gitcode.com/AI4Science/ProteinNova) |
| RiceFM | Single-cell foundation model | PyTorch | — | [AI4Science/RiceFM](https://gitcode.com/AI4Science/RiceFM) |
| OligoFormer-npu | siRNA silencing efficiency prediction | PyTorch | — | [AI4Science/OligoFormer-npu](https://gitcode.com/AI4Science/OligoFormer-npu) |
| ReactGen | Chemical reaction generation foundation model (forward / retrosynthesis / solvent) | PyTorch | — | [AI4Science/ReactGen](https://gitcode.com/AI4Science/ReactGen) |

## Ecosystem and Toolkit Repos (not single models)

| Repo | Description | Link |
| --- | --- | --- |
| LifeScienceSDK | Life-science Ascend inference acceleration suite (operators and models for small-molecule / macromolecule drug R&D and clinical-trial scenarios) | [AI4Science/LifeScienceSDK](https://gitcode.com/AI4Science/LifeScienceSDK) |
| deepchem-ascend | DeepChem Ascend adaptation (downstream repo, changes merged upstream) | [AI4Science/deepchem-ascend](https://gitcode.com/AI4Science/deepchem-ascend) |
| dgl-lifesci | DGL-LifeSci Ascend migration | [AI4Science/dgl-lifesci](https://gitcode.com/AI4Science/dgl-lifesci) |
| AscendAI4S | SOTA model adaptation hub for typical AI4S scenarios (drug discovery, materials chemistry, etc.) | [AI4Science/AscendAI4S](https://gitcode.com/AI4Science/AscendAI4S) |

## Notes

- The organization / source column follows what the model READMEs state or what is publicly verifiable; "—" means not stated in the adaptation docs;
- Model submission and merge rules of the AI4Science community (the AI4Science organization on GitCode, not the CANN SIG this repository belongs to) are documented in [the LifeScience repo README](https://gitcode.com/AI4Science/LifeScience): code into the discipline repo, weights on Modelers.cn, homepage sync, and discipline-lead review; that process is independent of the `models/` directory conventions of this repository;
- This inventory is a static snapshot; the up-to-date directory is [AI4Science/LifeScience/tree/main/PyTorch](https://gitcode.com/AI4Science/LifeScience/tree/main/PyTorch).
