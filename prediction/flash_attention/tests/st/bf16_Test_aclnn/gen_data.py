#!/usr/bin/python3
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import os

import torch

# from precision_compare import data_compare


def tsoftmax(x):
    x_max = torch.max(x, dim=-1, keepdims=True)[0]
    x_sub = x.sub(x_max)
    y = torch.exp(x_sub)
    x_sum = y.sum(dim=-1, keepdims=True)
    ans = y.div(x_sum)
    return ans, x_max, x_sum


def tforward(q, k, v, pse, scale):
    qk = (torch.matmul(q, k.permute(0, 1, 3, 2)) + pse).mul(scale)
    softmax_res, x_max, x_sum = tsoftmax(qk)
    y = torch.matmul(softmax_res, v)
    return y, softmax_res, x_max, x_sum


def simple_softmax(src, max, sum):
    dst = torch.exp(src - max) / sum
    return dst


def tbackward(dx, q, k, v, pse, x_max, x_sum, atten_in, scale):
    # SubGraphA
    qk = (torch.matmul(q, k.permute(0, 1, 3, 2)) + pse).mul(scale)
    p = simple_softmax(qk, x_max, x_sum)

    # SubGraphB
    softmax_grad = (dx * atten_in).sum(dim=-1, keepdims=True)
    dp = torch.matmul(dx, v.permute(0, 1, 3, 2))
    ds = p * (dp - softmax_grad)

    ds.numpy().reshape(-1).tofile("./input/input_ds.bin")

    dv = torch.matmul(p.permute(0, 1, 3, 2), dx)
    dq = torch.matmul(ds, k) * scale
    dk = torch.matmul(ds.permute(0, 1, 3, 2), q) * scale
    dpse = (
        torch.sum(
            ds,
            dim=tuple(i for i, d in enumerate(pse.shape) if d == 1),
            keepdim=True,
        )
        * scale
    )
    return dq, dk, dv, dpse


def main():
    b = 2
    n = 2
    sq = 4  # 40
    skv = 4  # 40
    d = 128
    scale = 0.7

    # 原始输入bf16
    # 标杆输入bf16.to(fp32)，标杆输出fp32
    # FA输入bf16，FA输出bf16
    # 精度比对：FA输出bf16.to(fp32)，标杆输出fp32

    # 原始输入bf16
    q = torch.rand(b, n, sq, d).to(torch.bfloat16)
    k = torch.rand(b, n, skv, d).to(torch.bfloat16)
    v = torch.rand(b, n, skv, d).to(torch.bfloat16)
    pse = torch.rand(1, n, sq, skv).to(torch.bfloat16)  # 1NSS
    dx = torch.rand(b, n, sq, d).to(torch.bfloat16)
    os.system("mkdir -p input")
    os.system("mkdir -p output")

    # 辅助函数：将tensor保存为二进制文件，处理bfloat16的情况
    def save_tensor_to_file(tensor, filename):
        if tensor.dtype == torch.bfloat16:
            # bfloat16需要转换为uint16保存（bfloat16在内存中就是16位整数）
            tensor_uint16 = tensor.cpu().view(torch.uint16)
            tensor_uint16.numpy().reshape(-1).tofile(filename)
        else:
            tensor.numpy().reshape(-1).tofile(filename)

    # FA输入和输出 bf16, bfloat16需要转换为uint16保存（bfloat16在内存中就是16位整数
    # q.cpu().view(torch.uint16).numpy().reshape(-1).tofile("./input/input_q.bin")
    save_tensor_to_file(q, "./input/input_q.bin")
    # k.cpu().view(torch.uint16).numpy().reshape(-1).tofile("./input/input_k.bin")
    save_tensor_to_file(k, "./input/input_k.bin")
    # v.cpu().view(torch.uint16).numpy().reshape(-1).tofile("./input/input_v.bin")
    save_tensor_to_file(v, "./input/input_v.bin")
    # pse.cpu().view(torch.uint16).numpy().reshape(-1).tofile("./input/input_pse.bin")
    save_tensor_to_file(pse, "./input/input_pse.bin")
    # dx.cpu().view(torch.uint16).numpy().reshape(-1).tofile("./input/input_dx.bin")
    save_tensor_to_file(dx, "./input/input_dx.bin")

    # 标杆输入bf16.to(fp32)
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    v = v.to(torch.float32)
    pse = pse.to(torch.float32)
    dx = dx.to(torch.float32)
    # 标杆输入和输出fp32
    atten_in, softmax_res, x_max, x_sum = tforward(q, k, v, pse, scale)

    broadcasted_x_max = x_max.expand(-1, -1, -1, 8)
    broadcasted_x_sum = x_sum.expand(-1, -1, -1, 8)
    # FA输入和输出 f16
    atten_in_bf16 = atten_in.to(torch.bfloat16)
    # atten_in_bf16.cpu().view(torch.uint16).numpy().reshape(-1).tofile("./input/input_atten_in.bin")
    save_tensor_to_file(atten_in_bf16, "./input/input_atten_in.bin")

    broadcasted_x_max.numpy().reshape(-1).tofile("./input/input_x_max.bin")
    broadcasted_x_sum.numpy().reshape(-1).tofile("./input/input_x_sum.bin")
    # 标杆输入bf16.to(fp32)
    grad_q_golden, grad_k_golden, grad_v_golden, grad_pse_golden = tbackward(
        dx, q, k, v, pse, x_max, x_sum, atten_in, scale
    )
    # 标杆输入f16.to(fp32)，标杆输出fp32
    grad_q_golden.numpy().reshape(-1).tofile("./output/output_grad_q_golden.bin")
    grad_k_golden.numpy().reshape(-1).tofile("./output/output_grad_k_golden.bin")
    grad_v_golden.numpy().reshape(-1).tofile("./output/output_grad_v_golden.bin")
    grad_pse_golden.numpy().reshape(-1).tofile("./output/output_grad_pse_golden.bin")


if __name__ == "__main__":
    main()
