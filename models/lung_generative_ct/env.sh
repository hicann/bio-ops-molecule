#!/usr/bin/env bash
# Source this file (do not execute it):
#   source env.sh
#
# CANN: source the matched set_env.sh first, e.g.
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
#
# 容器需 --shm-size>=16g（默认 64M 会崩 nnUNet pin_memory，实测）。

# Memory allocator: 不要加 expandable_segments —— torch_npu 2.10 上
# ALLOC_CONF 三件套互斥（硬错误，实测）。
export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256,garbage_collection_threshold:0.6
export OOM_SNAPSHOT_ENABLE=1

# GroupNorm 融合补丁默认开（scripts/gn_patch.py）; 0 = 原路。
export MAISI_GN_OPT=${MAISI_GN_OPT:-1}

# MAISI_SW_BATCH: 解码滑窗窗批（默认 1=原行为）。实测 4 反慢 5.6×
# （多窗同驻留→分配器慢路径, BENCHMARK §2 负结果）, 正常部署无需设置。

# HF_ENDPOINT 镜像可选（离线机为 no-op）:
# export HF_ENDPOINT=https://hf-mirror.com

# TASK_QUEUE_ENABLE: 容器默认已 1（实测 2 无增益），无需再设。
