#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    if [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        _ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
    else
        _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi
source $_ASCEND_INSTALL_PATH/bin/setenv.bash
export DDK_PATH=$_ASCEND_INSTALL_PATH
export NPU_HOST_LIB=$_ASCEND_INSTALL_PATH/lib64

# 支持命令行参数：N, S1, S2, B
# 用法: ./run.sh [N] [S1] [S2] [B]
# 示例: ./run.sh 4 100 100  (N=4, S1=100, S2=100, B=1默认)
#        ./run.sh 4 550      (N=4, S1=550, S2=550, B=1默认)
#        ./run.sh 4 100 100 100  (N=4, S1=100, S2=100, B=100)
#        ./run.sh 4 100 100 1   (N=4, S1=100, S2=100, B=1)


FAG_N=${1:-4}      # 默认N=4
FAG_S1=${2:-4}     # 默认S1=4
FAG_S2=${3:-$FAG_S1}  # 默认S2=S1
FAG_B=1            # 默认B=1
FAG_D=16           # 默认D=16
FAG_MASK="random"  # 默认causal mask  choices=['none', 'causal', 'random']

# # 解析参数，处理 --skip-build 标志和数据类型
# for arg in "$@"; do
#     if [ "$arg" = "--skip-build" ]; then
#         SKIP_BUILD=true
#     elif [[ "$arg" =~ ^(f32|f16|bf16|float32|float16|bfloat16)$ ]]; then
#         FAG_DTYPE="$arg"
#     fi
# done

# 提取数字参数（排除 --skip-build 和数据类型参数）
NUM_ARGS=()
for arg in "$@"; do
    if [ "$arg" != "--skip-build" ] && [[ ! "$arg" =~ ^(f32|f16|bf16|float32|float16|bfloat16)$ ]] && [[ "$arg" =~ ^[0-9]+$ ]]; then
        NUM_ARGS+=("$arg")
    fi
done

# 根据数字参数数量设置值
if [ ${#NUM_ARGS[@]} -ge 1 ]; then
    FAG_N=${NUM_ARGS[0]}
fi
if [ ${#NUM_ARGS[@]} -ge 2 ]; then
    FAG_S1=${NUM_ARGS[1]}
    FAG_S2=$FAG_S1  # 默认S2=S1
fi
if [ ${#NUM_ARGS[@]} -ge 3 ]; then
    FAG_S2=${NUM_ARGS[2]}
fi
if [ ${#NUM_ARGS[@]} -ge 4 ]; then
    FAG_B=${NUM_ARGS[3]}
fi

echo "=========================================="
echo "Test Configuration:"
echo "  N (heads) = $FAG_N"
echo "  S1 (seq_len) = $FAG_S1"
echo "  S2 (seq_len) = $FAG_S2"
echo "  B (batch) = $FAG_B"
echo "  mask = $FAG_MASK"
echo "=========================================="

rm -rf $HOME/ascend/log/*
rm -f ./input/*.pt
rm -f ./output/*.pt

# 生成测试数据
python3 gen_data_bf16.py --b $FAG_B --n $FAG_N --s1 $FAG_S1 --s2 $FAG_S2 --mask_type $FAG_MASK

if [ $? -ne 0 ]; then
    echo "ERROR: generate input data failed!"
    exit 1
fi
echo "INFO: generate input data success!"

# 运行pytorch代码
python test_fag_torch_bf16.py --b $FAG_B --n $FAG_N --s1 $FAG_S1 --s2 $FAG_S2
if [ $? -ne 0 ]; then
    echo "ERROR: run test_fag_torch_bf16.py failed!"
    exit 1
fi

# real1 golden1
# real2 golden2 ...
python3 verify_result_bf16.py output/output_dq.pt output/output_grad_q_golden.pt \
    output/output_dk.pt output/output_grad_k_golden.pt \
    output/output_dv.pt output/output_grad_v_golden.pt \
    output/output_dpse.pt output/output_grad_pse_golden.pt
if [ $? -eq 0 ]; then
    echo ""
    echo "#####################################"
    echo "INFO: you have passed the Precision!"
    echo "#####################################"
    echo ""
else
    echo "ERROR: verify_result_bf16.py failed!"
    exit 1
fi
