# License notices / 许可说明

## 1. 本目录代码

本目录代码按目标仓 `bio-ops-molecule` 的根许可证 **CANN Open Software License Agreement
Version 2.0** 提交。该许可允许使用、修改、集成与分发，但限于华为 AI 处理器上的系统，
衍生作品同受此约束。

## 2. 上游模型与依赖

本目录不修改任何上游模型结构与权重；MONAI MAISI 以 bundle v1.0.2 原样加载。

| 组件 | 许可 | 说明 |
|---|---|---|
| MONAI | Apache-2.0 | 模型实现（MAISI 网络） |
| MAISI `maisi_ct_generative` | 见 HF model card 与 bundle 内 `LICENSE` | 权重不随仓分发，仅提供获取方式 |
| TotalSegmentator | Apache-2.0（代码）；权重按官方 release 条款 | 可选依赖，用于分割评价；权重不随仓分发 |
| nnUNetv2 | Apache-2.0 | TotalSegmentator 依赖 |
| PyTorch / torch_npu | BSD-3-Clause | 由运行环境镜像提供 |

## 3. 公网地址声明

本目录代码与文档中引用的公网地址如下，均为上游依赖的官方获取入口，运行时不自动访问：

| 类型 | 文件 | 地址 | 用途 |
|---|---|---|---|
| 依赖 | `README.md`、`README_EN.md`、`docs/WEIGHTS.md` | https://huggingface.co/MONAI/maisi_ct_generative | MAISI 模型包与权重获取 |
| 依赖 | `README.md`、`README_EN.md`、`docs/WEIGHTS.md`、`env.sh` | https://hf-mirror.com | Hugging Face 镜像站（可选，`HF_ENDPOINT`） |
| 依赖 | `docs/WEIGHTS.md` | https://github.com/wasserth/TotalSegmentator/releases | TotalSegmentator 权重获取（可选） |
| 依赖 | `README.md`、`README_EN.md` | https://github.com/wasserth/TotalSegmentator | 评价环节所用分割工具的项目主页 |

## 4. 数据

本目录不包含任何患者数据、医学影像、DICOM 文件或派生标注。

- `examples/` 下的 toy 标签由 `scripts/make_toy_label.py` 合成，为几何占位体，不含真实解剖信息。
- 文档中的 Case A / Case B 仅指代两例去标识化测试输入，只发布计时与聚合指标，数据本体不随仓分发。
- 定量复现建议使用 LIDC-IDRI 公开数据集，须遵守 TCIA 数据使用协议与引用要求；
  本目录不打包该数据集的任何原件或派生物。

## 5. 权重

本目录不包含 `*.pt`、`*.ckpt` 或任何模型权重文件。MAISI 与 TotalSegmentator 权重的
获取方式见 `docs/WEIGHTS.md`。实测性能类数字均以公开 base 权重测得；[`BENCHMARK.md §6`](BENCHMARK.md)
已知边界中标注 ft 的观察使用内部微调 ckpt（不随仓分发），不影响性能类结论。
