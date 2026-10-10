#!/bin/bash
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# ======================================================================================================================
# bio-ops-molecule 仓 CI 编译入口：遍历仓内全部算子工程逐个出包编译。
# 各算子工程的环境准备与编译指导见对应工程 README.md（当前：prediction/flash_attention/README.md）。
# ======================================================================================================================

set -o pipefail

CURRENT_DIR=$(dirname $(readlink -f ${BASH_SOURCE[0]}))

# 默认编译目标 SoC，可通过 --soc=xxx 覆盖（支持逗号分隔多个，透传给子工程 build.sh）
SOC_VERSION="ascend910b"

# 仓内全部算子工程及其算子清单，新增算子工程时在此追加一行
# 格式："工程相对路径:算子列表(逗号分隔)"
OPERATOR_PROJECTS=(
    "prediction/flash_attention:flash_attention_score,flash_attention_score_grad"
)

function usage() {
    echo "build script for bio-ops-molecule repository (CI entry)"
    echo "Usage:"
    echo "    bash build.sh [OPTIONS]"
    echo "Options:"
    echo "    --soc=soc_version    Compile for specified Ascend SoC (comma-separated for multiple), default: ascend910b"
    echo "    -h, --help           Print usage"
    echo "Examples:"
    echo "    bash build.sh                        # 以默认 soc=ascend910b 编译仓内全部算子"
    echo "    bash build.sh --soc=ascend910_93     # 指定 A3(910C) 目标编译"
}

while [[ $# -gt 0 ]]; do
    case $1 in
    --soc=*)
        SOC_VERSION="${1#*=}"
        shift
        ;;
    --soc)
        shift
        if [[ $# -eq 0 ]]; then
            echo "[ERROR] --soc requires a value."
            usage
            exit 1
        fi
        SOC_VERSION="$1"
        shift
        ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        echo "[ERROR] Unsupported option: $1"
        usage
        exit 1
        ;;
    esac
done

SUCCEEDED_PROJECTS=()
FAILED_PROJECTS=()

for entry in "${OPERATOR_PROJECTS[@]}"; do
    project_dir="${entry%%:*}"
    ops_list="${entry#*:}"
    project_build="${CURRENT_DIR}/${project_dir}/build.sh"

    echo "==================================================================================================="
    echo "[INFO] Building operators in ${project_dir} (soc: ${SOC_VERSION}, ops: ${ops_list})"
    echo "==================================================================================================="

    if [[ ! -f "${project_build}" ]]; then
        echo "[ERROR] build.sh not found: ${project_build}"
        FAILED_PROJECTS+=("${project_dir}")
        continue
    fi

    if bash "${project_build}" --pkg --soc="${SOC_VERSION}" --ops="${ops_list}"; then
        SUCCEEDED_PROJECTS+=("${project_dir}")
        echo "[INFO] Build succeeded: ${project_dir}"
    else
        echo "[ERROR] Build failed: ${project_dir}"
        FAILED_PROJECTS+=("${project_dir}")
    fi
done

echo "==================================================================================================="
echo "[INFO] Build summary"
echo "==================================================================================================="
for project_dir in "${SUCCEEDED_PROJECTS[@]}"; do
    echo "[INFO] SUCCESS  ${project_dir}"
    ls -l "${CURRENT_DIR}/${project_dir}/build_out/"*.run 2>/dev/null || true
done
for project_dir in "${FAILED_PROJECTS[@]}"; do
    echo "[ERROR] FAILED   ${project_dir}"
done

if [[ ${#FAILED_PROJECTS[@]} -gt 0 ]]; then
    echo "[ERROR] Operator build failed, failed projects: ${FAILED_PROJECTS[*]}"
    exit 1
fi

echo "[INFO] All operator projects built successfully."
exit 0
