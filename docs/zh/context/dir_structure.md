# 目录结构

简体中文 | [English](../../en/context/dir_structure.md)

```
bio-ops-molecule
├── prediction/                  # 预测类算子
│   └── flash_attention/         # FlashAttention 独立算子工程（CANN 自定义算子）
│       ├── attention/           # attention 类算子
│       │   ├── common/          # attention 类算子公共依赖（FA 前向/反向共用）
│       │   ├── flash_attention_score/      # FlashAttentionScore 前向算子交付件
│       │   └── flash_attention_score_grad/ # FlashAttentionScoreGrad 反向算子（dPse 实现版本）
│       ├── gmm/                 # gmm 类公共依赖（common/cgmct AscendC 公共模板，构建系统引用）
│       ├── common/              # 基础公共件（stub、公共头、tiling_base）
│       ├── cmake/               # 构建系统
│       ├── scripts/             # 打包与工具脚本
│       ├── tests/              # 测试用例（aclnn 直调 / PyTorch 路径，见 tests/README.md）
│       ├── build.sh             # 构建入口
│       ├── README.md            # 构建与测试说明（容器环境、soc 版本）
│       └── README_EN.md         # 构建与测试说明英文版
├── simulation/                  # 模拟类算子（分子动力学等场景）
├── models/                      # 行业模型目录（模型/模型适配示例）
│   ├── README.md                # 目录说明与新增模型规范（每个模型一个 snake_case 子目录）
│   └── README_EN.md             # 目录说明英文版
├── docs/                        # 项目文档
│   ├── zh/context/              # 中文说明文档
│   └── en/context/              # 英文说明文档（与 zh 逐文件对应）
├── .gitcode/                    # gitcode 平台 Issue 模板与 CI 流水线配置
├── build.sh                     # CI 编译入口：遍历仓内全部算子工程出包编译（--soc 可传参）
├── README.md                    # 项目说明（版本配套、源码下载、编译、算子说明等）
├── README_EN.md                 # 项目说明英文版
├── LICENSE                      # CANN Open Software License Agreement Version 2.0
├── CONTRIBUTING.md              # 贡献指南
├── SECURITY.md                  # 安全声明
├── OAT.xml                      # 开源审查配置
└── Third_Party_Open_Source_Software_Notice  # 第三方开源软件声明
```

## 目录说明

- **prediction/**：预测类算子目录，存放 AI 推理/训练加速类算子工程。当前包含 FlashAttention（前向 + 反向 dPse 版本）。
- **simulation/**：模拟类算子目录，面向分子动力学等科学计算模拟场景，算子工程按 `simulation/<算子类>/` 结构组织，结构与构建方式参考 [prediction/flash_attention](../../../prediction/flash_attention/README.md)。
- **models/**：行业模型目录，存放行业模型与模型适配示例，与算子目录（`prediction/`、`simulation/`）正交，不要求模型调用仓内算子；使用了仓内算子的，在模型 README 中注明对应算子工程。每个模型一个 `models/<model>/`（snake_case）子目录，目录组织参考 [cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) 的 `models/`，详见 [models/README.md](../../../models/README.md)；本目录不参与根 `build.sh` 的算子出包编译。
- **docs/**：项目文档目录，按语言分 `zh/`、`en/` 两个子目录，文件一一对应。
- **build.sh**：CI 编译入口脚本，遍历仓内全部算子工程执行出包编译，默认 `soc=ascend910b`，可通过 `--soc=xxx` 指定目标 SoC；新增算子时需同步更新其中的 `OPERATOR_PROJECTS` 数组（详见根 README「编译」一节）。
