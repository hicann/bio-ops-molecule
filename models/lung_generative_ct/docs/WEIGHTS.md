# 权重与数据获取（本仓不打包任何权重/患者数据）

## 1. MAISI bundle（推理必需，~2.5 GB）

上游：HuggingFace `MONAI/maisi_ct_generative`，**钉 tag `1.0.2`**。

```bash
# 有外网（国内走镜像）; --include 只取渲染所需件 ≈2.5 GB
# （bundle 全量 16.5 GB: datasets/ 12.2 GB + 掩膜库/训练侧权重 ~1.8 GB 不需要）
HF_ENDPOINT=https://hf-mirror.com hf download MONAI/maisi_ct_generative \
  --revision 1.0.2 --local-dir models/maisi/maisi_ct_generative \
  --include "configs/*" "scripts/*" "models/autoencoder.pt" \
            "models/controlnet.pt" "models/diffusion_unet.pt" "LICENSE"
```

只跑渲染时最少需要：

```text
models/maisi/maisi_ct_generative/
├── configs/          # inference.json / label_dict.json 等
├── scripts/          # rectified_flow.py 等
└── models/
    ├── autoencoder.pt      # 84 MB
    ├── controlnet.pt       # 288 MB
    └── diffusion_unet.pt   # 2.17 GB
```

`datasets/`（12.2 GB 候选 mask 库）与掩膜库/训练侧权重（`mask_generation_*`、
`input_unet3d_*`、`controlnet-20datasets-*`，合计 ~1.8 GB）**不需要**（显式标签管线不用）。

**无外网机器**：在联网机下载后按上述目录打包带入（scp/rsync），机上不再跑 hf/git。
许可：按 HF model card 与 bundle 内 LICENSE 使用；本仓不再分发。

## 2. TotalSegmentator 权重（可选：标签制备与 TS 评价链；README 命令形态 ~0.4 GB）

上游：GitHub `wasserth/TotalSegmentator` Releases（免费任务无需 license）。
`total` 任务有 `--fast` / 默认两种形态（产物同构，精度与耗时不同），
README 真实数据路径用 `--fast`：

- `total --fast`（README 命令、BENCHMARK 实测口径）→
  `Dataset297_TotalSegmentator_total_3mm_1559subj`（v2.0.0-weights；3 mm 单模型，135 MB）
- `total` 默认形态（分割精度更高、更慢）→ `Dataset291–295` 五个分区模型
  （v2.0.0-weights；1.5 mm，各 ~234 MB、合计 ~1.2 GB，首次运行自动下载）
- `lung_vessels` → `Dataset117_lung_airways_arteries_veins_282subj`（v2.5.0-weights；230 MB）

落位 `~/.totalsegmentator/nnunet/results/`（或 `TOTALSEG_WEIGHTS_PATH` 覆盖）；
TS 检测到任务目录已存在即跳过下载。GitHub 直连慢时用 aria2 多线程 + Range 续传。
许可：TS 代码 Apache-2.0；权重按官方 release 条款。

## 3. 微调权重（不公开）

本仓不含微调权重。BENCHMARK 的性能类数字（时延/显存/算子计数/渲染与 GroupNorm 对照）
均以公开 base 权重测得；[`BENCHMARK.md §6`](BENCHMARK.md) 已知边界中标注 ft 的观察（条件消融、
分辨率阶梯）使用内部微调 ControlNet ckpt（**不随仓分发**），方向性结论可用 base 权重
跑同口径消融验证。

## 4. 输入数据

- **冒烟**：`python scripts/make_toy_label.py --size 512 --spacing 1.0 --out examples/toy_label_512.nii.gz`
  （合成几何，非解剖真值，无患者信息）。
- **定量复现**：建议 **LIDC-IDRI**（TCIA 公开数据集）：
  - 遵守 TCIA Data Usage Agreement 与引用规范；不做再识别；
  - **本仓不打包 DICOM**——用 `idc-index` 等工具自行下载；
  - 标签制备：`scripts/build_label.py`（TS `total` + `lung_vessels` 两任务目录 → 132 类
    条件标签；语义子集见 configs/label_map.json）；
  - 引用：Armato SG III, et al. The Lung Image Database Consortium (LIDC) and Image Database
    Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans.
    Med Phys. 2011;38(2):915-931.（及 TCIA 数据 DOI）
- BENCHMARK 中 Case A / Case B 为去标识化胸部 CT，仅发布计时与聚合指标，数据本体不随仓分发。
