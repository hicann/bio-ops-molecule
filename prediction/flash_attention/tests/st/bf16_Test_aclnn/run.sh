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

rm -rf $HOME/ascend/log/*
rm -f ./input/*.bin
rm -f ./output/*.bin

python3 gen_data.py

if [ $? -ne 0 ]; then
    echo "ERROR: generate input data failed!"
    exit 1
fi
echo "INFO: generate input data success!"
set -e
rm -rf build
mkdir -p build
cmake -B build
cmake --build build -j
(
    cd build
    ./execute_fag_op
)

# real1 golden1
# real2 golden2 ...
python3 verify_result.py output/output_dq.bin output/output_grad_q_golden.bin \
    output/output_dk.bin output/output_grad_k_golden.bin \
    output/output_dv.bin output/output_grad_v_golden.bin \
    output/output_dpse.bin output/output_grad_pse_golden.bin
if [ $? -eq 0 ]; then
    echo ""
    echo "#####################################"
    echo "INFO: you have passed the Precision!"
    echo "#####################################"
    echo ""
fi

#     grad_q_golden.numpy().reshape(-1).tofile("./output/output_grad_q_golden.bin")
#     grad_k_golden.numpy().reshape(-1).tofile("./output/output_grad_k_golden.bin")
#     grad_v_golden.numpy().reshape(-1).tofile("./output/output_grad_v_golden.bin")
#     grad_pse_golden.numpy().reshape(-1).tofile("./output/output_grad_pse_golden.bin")
#   PrintOutResult(dqShape, &dqDeviceAddr, "../output/output_dq.bin");
#   PrintOutResult(dkShape, &dkDeviceAddr, "../output/output_dk.bin");
#   PrintOutResult(dvShape, &dvDeviceAddr, "../output/output_dv.bin");
#   PrintOutResult(dpseShape, &dvDeviceAddr, "../output/output_dpse.bin");
