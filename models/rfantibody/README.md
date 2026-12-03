# RFantibody 抗体设计流水线（MindSpore）

> 📖 **语言**: [中文](README.md) | [English](README_EN.md)

## 背景

RFantibody 是一条端到端的抗体设计流水线：从给定的靶点蛋白出发，
依次完成"骨架生成 → 序列设计 → 结构预测与筛选"：

```
1. RFdiffusion   —— 抗体/纳米抗体骨架生成（RFantibody 采样器 AbSampler）
2. ProteinMPNN   —— 对生成的骨架进行序列设计
3. AlphaFold3    —— 复合物结构预测与打分
4. screen        —— AF3 置信度筛选（ranking_score/ipTM/pTM/PAE，可选）
```

本目录基于 [MindScience](https://gitcode.com/mindspore/mindscience)
`MindSPONGE/applications` 构建：仅新增 `script/` 目录，将 `rf_diffusion`、
`proteinmpnn`、`AlphaFold3` 三个上游模型的推理端到端串成抗体设计流水线；
三个模型目录均直接使用上游 MindScience 自带实现，不做任何修改。

三个模型分别支持：

- **RFdiffusion**：无条件蛋白生成、motif scaffolding、对称寡聚体设计、
  binder 设计、抗体/纳米抗体设计（RFantibody）、partial diffusion 等；
- **ProteinMPNN**：给定骨架上的序列设计，并与 RFantibody 抗体工具集成；
- **AlphaFold3**：蛋白/DNA/RNA/小分子复合物结构预测与置信度打分。

## 安装

1. 建立部署根目录，克隆本代码仓与 MindScience 基座仓库：

   ```bash
   ROOT=$HOME/rfantibody
   mkdir -p $ROOT && cd $ROOT
   git clone https://gitcode.com/cann/bio-ops-molecule.git
   git clone https://gitcode.com/mindspore/mindscience.git
   ```

2. 将本目录的 `script/` 复制到上游 applications 目录下
   （本目录与 `mindscience/` 并列放置，按实际路径调整）：

   ```bash
   RFANTIBODY=$ROOT/bio-ops-molecule/models/rfantibody
   APP=$ROOT/mindscience/MindSPONGE/applications
   cp -rf $RFANTIBODY/script $APP/
   ```

   也可不复制、原地运行本仓中的 `script/`（`bash $RFANTIBODY/script/...`），
   只需保证 `pipeline_config.sh` 中的 `MINDSPONGE_APP_DIR` 指向 applications
   目录（或用 `--app-dir` 参数传入）。

3. 按上游 MindScience 各模型目录的 README 安装三个模型
   （依赖、环境配置、权重与数据库，统一使用一个 python>=3.11 的 conda 环境）：

   - RFdiffusion：[rf_diffusion README](https://gitcode.com/mindspore/mindscience/blob/master/MindSPONGE/applications/rf_diffusion/README.md)
   - ProteinMPNN：[proteinmpnn README](https://gitcode.com/mindspore/mindscience/blob/master/MindSPONGE/applications/proteinmpnn/README.md)
   - AlphaFold3：[AlphaFold3 README](https://gitcode.com/mindspore/mindscience/blob/master/MindSPONGE/applications/AlphaFold3/README.md)

   提示：RFdiffusion 权重可用上游自带的 `scripts/download_models.sh` 下载；
   流水线运行时会自动设置 RFdiffusion 所需的 PYTHONPATH。

## 部署配置

所有机器相关路径（数据库、权重、Python 解释器、CANN、NPU 列表等）统一在
`$APP/script/pipeline_config.sh` 一处维护，换机部署只需修改该文件。
优先级：脚本命令行参数 > 同名环境变量 > 配置文件默认值。

## 运行步骤

先在 `$APP/script/pipeline_config.sh` 中填好数据库/权重/解释器路径，然后：

```bash
ROOT=$HOME/rfantibody
APP=$ROOT/mindscience/MindSPONGE/applications

# 每次运行使用唯一目录(时间戳), 也可自行命名为有意义的标识(如 ab_rsv_001)
RUN_ID=$(date +%Y%m%d_%H%M%S)
RUN_DIR=$ROOT/runs/$RUN_ID
mkdir -p $RUN_DIR

# 示例输入(RSV 靶点 rsv_site3.pdb / 抗体框架 hu-4D5-8_Fv.pdb)取自 RFantibody 官方示例
mkdir -p $APP/rf_diffusion/examples/antibody_pdbs
wget -P $APP/rf_diffusion/examples/antibody_pdbs \
  https://raw.githubusercontent.com/RosettaCommons/RFantibody/main/scripts/examples/example_inputs/rsv_site3.pdb \
  https://raw.githubusercontent.com/RosettaCommons/RFantibody/main/scripts/examples/example_inputs/hu-4D5-8_Fv.pdb

nohup bash $APP/script/run_full_antibody_pipeline.sh \
  --run-dir $RUN_DIR \
  --num-designs 600 \
  --npus 0,1 \
  --workers-per-npu 2 \
  --target-pdb "$APP/rf_diffusion/examples/antibody_pdbs/rsv_site3.pdb" \
  --framework-pdb "$APP/rf_diffusion/examples/antibody_pdbs/hu-4D5-8_Fv.pdb" \
  --ckpt $APP/rf_diffusion/models/RFdiffusion_Ab.ckpt \
  --diffuser-t 200 \
  --hotspots "[T305,T456]" \
  > $RUN_DIR/run.nohup.log 2>&1 &
```

各 step 的完整参数说明、输出目录结构、单步运行与性能记录见 `script/README.md`。
