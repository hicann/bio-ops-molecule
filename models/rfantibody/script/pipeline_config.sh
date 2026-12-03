#!/usr/bin/env bash
# ============================================================
# Antibody 流水线部署路径统一配置
# 供 run_full_antibody_pipeline.sh 与 run_*.sh(g) source。
#
# 优先级(高 -> 低):
#   1. 脚本命令行参数(--app-dir / --python / --db-dir ...)
#   2. 同名环境变量(export AF3_DB_DIR=... 后再运行脚本)
#   3. 本文件的默认值(当前机器实测可用路径)
# 换机器部署时只需要改本文件。
# 各路径变量相互独立(无派生锚点), 部署机按实际路径逐项填写, 或以同名环境变量覆盖。
#
# set -a: 以下变量自动 export, 子进程(python 等)可通过同名环境变量读取
#         (run_af3_batch.py 的默认值即由此联动生效)
# ============================================================
set -a

# MindSPONGE applications 目录(其下需有 rf_diffusion/ AlphaFold3/ proteinmpnn/,
# 其中 AlphaFold3 直接使用上游 MindScience 自带实现, 无需替换)
: "${MINDSPONGE_APP_DIR:=/path/to/mindscience/MindSPONGE/applications}"

# 流水线 Python 解释器(rfantibody conda 环境,含 RFdiffusion/AF3/MPNN 依赖)
: "${PIPELINE_PYTHON_BIN:=/root/miniconda3/envs/rfantibody/bin/python}"

# AlphaFold3 数据库目录
: "${AF3_DB_DIR:=/path/to/databases/alphafold3}"

# AlphaFold3 模型权重目录
: "${AF3_MODEL_DIR:=/path/to/weights/alphafold3}"

# HMMER 安装目录(含 bin/jackhmmer 等,AF3 数据管道使用)
: "${HMMER_HOME:=/usr/local}"

# Ascend CANN 环境脚本(仅作兜底:运行环境已加载 CANN 时不会被 source,
# 见 pipeline_utils.sh 的 source_cann_env;干净 shell/cron 场景才会用到)
: "${CANN_SET_ENV:=/usr/local/Ascend/ascend-toolkit/set_env.sh}"

# 默认使用的 NPU 列表
: "${NPUS:=0,1}"

set +a
