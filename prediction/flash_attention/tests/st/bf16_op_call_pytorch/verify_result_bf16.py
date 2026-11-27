#!/usr/bin/python3
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
import logging
import sys

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


LOSS = 15e-3  # bf16 精度
MINIMUM = 10e-10
# 配置logging
logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s"
)


def verify_result(real_result, golden):
    filePath = real_result
    filePathGolden = golden

    # bf16: FA输出bf16已经转换为fp32 vs 标杆输出fp32
    real_result = torch.load(real_result).numpy().reshape(-1)
    # real_result_uint16 = np.fromfile(real_result, dtype=np.uint16)
    # # torch uint16 to bf16 to fp32
    # real_result_tensor = torch.from_numpy(real_result_uint16).view(torch.bfloat16)
    # real_result = real_result_tensor.float().numpy()  # bf16 -> fp32

    # real_result = np.fromfile(real_result, dtype=np.float32)

    # 标杆输出是fp32
    # golden = np.fromfile(golden, dtype=np.float32)
    golden = torch.load(golden).numpy().reshape(-1)

    # print("real_result: ", real_result)
    result = np.abs(
        real_result - golden
    )  # computing the loss between real and golden results
    deno = np.maximum(
        np.abs(real_result), np.abs(golden)
    )  # get the maximum, in a new array
    result_atol = np.less_equal(result, LOSS)  # computing abs loss (jue dui wu cha)
    result_rtol = np.less_equal(
        result / np.add(deno, MINIMUM), LOSS
    )  # compinting relative loss (xiang dui wu cha)
    if not result_rtol.all() and not result_atol.all():
        if (
            np.sum(~result_rtol) > real_result.size * LOSS
            and np.sum(~result_atol) > real_result.size * LOSS
        ):  # wu cha chao chu yu qi, da yin cuo wu, return failuer
            logging.error(
                f"Compare failed! for {filePath}\n golden: {golden}\n real_result: {real_result}\n"
            )
            sys.exit(1)
    # logging.info(f"test pass")
    logging.info(f"Compare {filePath} and {filePathGolden} test pass")


if __name__ == "__main__":
    # 支持数据类型参数：verify_result.py  [real1] [golden1] [real2] [golden2] ...
    # dtype_str = 'f32'  # 默认
    # if len(sys.argv) > 1 and sys.argv[1] in ['f32', 'f16', 'bf16', 'float32', 'float16', 'bfloat16']:
    #     dtype_str = sys.argv[1]
    #     args_start = 2
    # else:
    #     args_start = 1

    # verify_result(sys.argv[args_start], sys.argv[args_start+1])
    # verify_result(sys.argv[args_start+2], sys.argv[args_start+3])
    # verify_result(sys.argv[args_start+4], sys.argv[args_start+5])
    # verify_result(sys.argv[args_start+6], sys.argv[args_start+7])

    verify_result(sys.argv[1], sys.argv[2])
    verify_result(sys.argv[3], sys.argv[4])
    verify_result(sys.argv[5], sys.argv[6])
    # ds_content = np.fromfile("./input/input_ds.bin", np.float32)
    # print(f"ds content:\n{ds_content}")
    verify_result(sys.argv[7], sys.argv[8])
