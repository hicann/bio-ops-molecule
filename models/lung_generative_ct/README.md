# 肺部 CT 生成模型昇腾适配示例（PyTorch / Ascend 910C）

> 📖 **语言**: 中文 | [English](README_EN.md)
> ⚠️ 研究/工程基线，**非医疗器械，不用于临床诊断**。

## 背景

我们探索生成式 CT：给定解剖标签，用生成式模型合成与之对应的三维胸部 CT，再用与真实
图像同一套分割与特征提取流程对生成图像做定量评价，判断其肺容量、气道、血管等结构
特征是否落在真实人群的范围内。生成的图像既可作为机制研究的对照，也可用于数据增强。

这条探索的一个核心目标是支持更多的气道代数。小气道研究（如 COPD）需要第 5 代以远的
细支气管，而已有生成式 CT 工作以肺叶、纵隔等大结构的接近真实为主，公开生成模型渲
不出这个粒度——我们用公开权重实测了这一边界：VAE 往返的气道分支恢复率在 384³ 档仅
46%/34%，根源是潜空间 4× 压缩的表征上限（见
[`docs/BENCHMARK.md §6`](docs/BENCHMARK.md)）。因此方案上借助 MAISI 与显式树
结合的混合路线：MAISI 生成气道主干，标签端种植解剖上合理的显式气道树以提供更深的
代数条件，读回端对外周气道盖章补足，以此支持比生成模型自身更多的代。本仓是该路线
中可公开复现的一段：昇腾平台适配、渲染管线与算子优化；树种植与盖章为模型侧组件，
不随本仓分发（盖章待病理条件化后另议）。包内 toy 标签自带的纯几何气道树是"标签端
带树"这一条件形态的最小示例（见
[`scripts/make_toy_label.py`](scripts/make_toy_label.py) 的 `--tree-gen`）。

生成环节借助 [MONAI MAISI](https://huggingface.co/MONAI/maisi_ct_generative)
（开源的 3D 潜扩散模型，ControlNet 条件控制）：输入 132 类解剖标签（RAS、带
spacing/origin），输出同网格胸部 CT（HU）。分割环节借助
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator)。两者均为现成工具，
结构与权重不做修改；本目录提供的是这套流程在昇腾 NPU 上的适配实现。

```text
132 类标签 → 8 位位平面条件 → ControlNet + 3D 潜扩散 UNet（RFlow，30 步）
           → VAE 滑窗解码（4× 上采样）→ CT（HU）
           → TotalSegmentator 分割 → 肺容量 / 气道 / 血管等结构特征
```

需要说明本示例的能力范围。肺叶、纵隔等较大结构与真实一致；气道方面，生成模型能可靠
画出的部分到第 5 代左右，第 6 代起明显缺失（代数观察来自
[`docs/BENCHMARK.md §6`](docs/BENCHMARK.md) 标注 ft 的内部微调记录，
权重不随仓分发，base 权重可做同向消融）。结构上限的机制证据以公开 base 权重测得：
VAE 往返的气道分支恢复率随潜体素增大单调劣化（384³ 档 46%/34%），根源是模型把图像
压缩四倍，与运行硬件无关；本目录的适配与优化不改变这一上限
（见 [`docs/BENCHMARK.md §6`](docs/BENCHMARK.md) 已知边界）。

与上游的关系：**模型结构/权重零修改**（直接用 MONAI bundle v1.0.2）；本目录新增的是
昇腾适配层、**MaisiGroupNorm3D 融合优化补丁**、算子级耗时分析方法。核心实测结果
（910C 单 die，512³@1.0）：

- **512³ 全胸渲染可运行**：sw48 滑窗，峰值 18.2 GB，原路 ~127 s/例（首跑；稳态 ~118 s）；
- **GroupNorm 补丁：解码 69.3 → 25.6 s（−63%）**，MAE 0.057 HU（>50 HU 体素 0%），
  端到端 −35%（稳态 118→76.3 s）；算子画像证实 var/VarCorrection 碎核清零、Free −92%；
- attention **全融合无 math 回退**、TS **无算子级 CPU 回退**（两个流行假设的实测证伪）；
- **算子级画像**把"时间花在哪"定量到算子级：该负载瓶颈不在数学核，在显存释放、
  dtype 转换、调度/同步。

完整数字与口径：[`docs/BENCHMARK.md`](docs/BENCHMARK.md)。
本目录**不参与根 `build.sh` 算子出包**；如后续将 GroupNorm 改造写成 Ascend C 算子，
另走 `prediction/` 流程。当前未使用仓内算子工程（`prediction/flash_attention` 等）。

## 安装

1. 环境（本适配实测基线）：CANN **9.2.1** + torch **2.10.0** + torch_npu **2.10.0.post7** +
   Python 3.12（aarch64 容器；`--shm-size=16g`；设备节点需含 `devmm_svm`/`hisi_hdc`）。
   其他 CANN / torch_npu 配对未在本示例验证（torch 与 torch_npu 须配对安装，勿混装）。
   - **勿让 pip 触碰 torch/torch_npu**（配对由镜像保证；依赖树顶掉 torch 的踩坑见
     [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md)）。

   ```bash
   source /usr/local/Ascend/cann/set_env.sh   # 按实际 CANN 路径
   python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())"
   pip install -r requirements.txt
   ```

2. 兼容层注入（**TS 等第三方 CLI 需要**；本包全部脚本自带兼容层加载，不依赖注入）：

   ```bash
   cp deploy/ascend/sitecustomize.py "$(python -c 'import site;print(site.getsitepackages()[0])')/"
   ```

   此后该环境所有 python 进程启动即挂 `transfer_to_npu`（`torch.cuda.*` 透明转 NPU，
   第三方库零改动；非昇腾环境静默跳过）。

3. 权重与数据：**本仓不打包**。MAISI bundle（~2.5 GB，钉 tag 1.0.2）与可选 TS 权重的
   获取方式、离线带入方法、LIDC-IDRI 公开数据条款见 [`docs/WEIGHTS.md`](docs/WEIGHTS.md)。

   ```bash
   HF_ENDPOINT=https://hf-mirror.com hf download MONAI/maisi_ct_generative \
     --revision 1.0.2 --local-dir models/maisi/maisi_ct_generative \
     --include "configs/*" "scripts/*" "models/autoencoder.pt" \
               "models/controlnet.pt" "models/diffusion_unet.pt" "LICENSE"
   ```
   `--include` 只取渲染所需件 ≈2.5 GB（bundle 全量 16.5 GB：`datasets/` 12.2 GB 与
   掩膜库/训练侧权重 ~1.8 GB 不需要，见 `docs/WEIGHTS.md`）。

## 部署配置

机器相关项集中在 [`env.sh`](env.sh)（**source，不要执行**）：

- `PYTORCH_NPU_ALLOC_CONF`：防碎片二件套（**torch_npu 2.10 上勿加 expandable_segments，互斥硬错误**）；
- `MAISI_GN_OPT`：GroupNorm 补丁开关（默认 `1`=融合+关释放 native16_noec；`0`=原路；
  其余值=补丁模式名，见 `scripts/gn_patch.py`）；
- `MAISI_SW_BATCH`：解码滑窗窗批（默认 `1`=原行为；实测 `4` 反慢 5.6×——多窗同驻留
  触发分配器慢路径，负结果勿盲改，见
  [`docs/BENCHMARK.md §2`](docs/BENCHMARK.md)）；
- `OOM_SNAPSHOT_ENABLE=1`；`TASK_QUEUE_ENABLE` 容器默认已 1（实测 2 无增益，勿盲改）。

渲染入口 `scripts/render.py` 的 bundle/标签/输出路径全部走命令行参数，无机器硬编码。

## 运行步骤

```bash
source env.sh

# 1) 合成 toy 标签（无患者数据；冒烟用，非解剖真值；含气管+纯几何小气道树）
python scripts/make_toy_label.py --size 512 --spacing 1.0 --out examples/toy_label_512.nii.gz
#    树默认 4 代；--tree-gen 6 加细可亲手复现 §6 表征上限（细分支渲不回属预期）

# 2) 渲染（512³@1.0；sw_size 是潜空间窗=输出/4，48 为单 die 64GB 级已验证主路）
python scripts/render.py \
  --bundle models/maisi/maisi_ct_generative \
  --label examples/toy_label_512.nii.gz \
  --output-size 512 --spacing 1.0 --steps 30 --seed 0 --sw-size 48 \
  --out outputs/toy_ct_512.nii.gz
# 吞吐档：--steps 20（质量中性，评价指标 ±0.7% 内）

# 3) HU 直读（不依赖 TS）
python scripts/eval_hu.py --ct outputs/toy_ct_512.nii.gz --label examples/toy_label_512.nii.gz

# 4) GroupNorm 补丁验证（CPU 数值/还原自检 → NPU 四组对照）
python scripts/gn_ab.py --selftest
python scripts/gn_ab.py --ab --label examples/toy_label_512.nii.gz \
  --bundle models/maisi/maisi_ct_generative --out outputs/gn_ab

# 5) 算子级耗时统计（torch_npu 2.10 方法已兼容；画原路基线先 MAISI_GN_OPT=0）
python scripts/op_profile.py --help
```

真实数据路径（可选；需自装 TotalSegmentator 并取得合规数据）：

```bash
# total 带 --fast（3 mm 单模型）：与 BENCHMARK 实测口径一致；去掉 --fast 换用
# 1.5 mm 五分区模型（分割更准更慢，权重 ~1.4 GB，见 docs/WEIGHTS.md §2）
TotalSegmentator -i case_ct.nii.gz -o ts_total -ta total --fast
TotalSegmentator -i case_ct.nii.gz -o ts_lv -ta lung_vessels
python scripts/build_label.py --dseg ts_total --lvseg ts_lv \
  --out examples/case_label.nii.gz --include-body
# 渲染命令同上，--label 换成 examples/case_label.nii.gz
```

## 性能记录

见 [`docs/BENCHMARK.md`](docs/BENCHMARK.md)（环境/口径/共享环境计时警示逐项标注）。摘要：

| 项 | 原路 | 补丁后 | 备注 |
|---|---|---|---|
| 512³ 解码（64 窗） | 69.3–71.6 s | **25.6 s（−63%）** | MAE 0.057 HU；多种子 3/3 复现 |
| 512³ 端到端 | ~118 s（稳态）/ ~127 s（首跑） | **76.3 s（−35%）** | steps20 吞吐档另见 [`docs/BENCHMARK.md §2`](docs/BENCHMARK.md)（质量中性） |
| 峰值显存 | 18.2 GB | 18.2 GB | 收益在时间；sw80 OOM 机制见上游注记 |
| TS 单例 | total 19.7 s（--fast 形态）/ lung_vessels 90 s | — | 禁回退清单为空 |

## 已知问题与上游反哺

- 踩坑清单（ALLOC_CONF 互斥、/dev/shm、weights_only、设备节点、表征边界等）：
  [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md)。
- **MONAI 1.6.2 两个 NPU 兼容缺陷 + 一个性能建议**（`_cat_inputs` 只特判 cuda、
  GroupNorm 逐组物化、save_mem 逐块整池释放），含修复建议与实测证据：
  [`docs/MONAI_UPSTREAM_NOTES.md`](docs/MONAI_UPSTREAM_NOTES.md)——欢迎转提上游。

## 数据与许可

- 不含患者数据/权重/DICOM；toy 标签为合成几何；定量复现建议 LIDC-IDRI（TCIA 条款，
  见 [`docs/WEIGHTS.md`](docs/WEIGHTS.md)）。
- 第三方许可（MONAI Apache-2.0 / torch_npu BSD-3 / MAISI·TS 权重上游条款）：
  [`docs/license_notices.md`](docs/license_notices.md)。
- 本目录贡献按目标仓 CANN Open Software License 2.0 提交。

## 致谢

MONAI / MAISI（Project MONAI）、TotalSegmentator（Wasserthal et al.）、
TorchNPU（Ascend for PyTorch 社区，`transfer_to_npu` 兼容层）。
