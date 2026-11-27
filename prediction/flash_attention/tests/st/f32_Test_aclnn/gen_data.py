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

import numpy as np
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
    dst = np.exp(src - max) / sum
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
    n = 1
    sq = 4  # 40
    skv = 4  # 40
    d = 128
    scale = 0.7

    q = torch.rand(b, n, sq, d).to(torch.float32)
    k = torch.rand(b, n, skv, d).to(torch.float32)
    v = torch.rand(b, n, skv, d).to(torch.float32)
    pse = torch.rand(1, n, sq, skv).to(torch.float32)  # 1NSS
    dx = torch.rand(b, n, sq, d).to(torch.float32)

    atten_in, softmax_res, x_max, x_sum = tforward(q, k, v, pse, scale)

    broadcasted_x_max = x_max.expand(-1, -1, -1, 8)
    broadcasted_x_sum = x_sum.expand(-1, -1, -1, 8)

    os.system("mkdir -p input")
    os.system("mkdir -p output")

    q.numpy().reshape(-1).tofile("./input/input_q.bin")
    k.numpy().reshape(-1).tofile("./input/input_k.bin")
    v.numpy().reshape(-1).tofile("./input/input_v.bin")
    pse.numpy().reshape(-1).tofile("./input/input_pse.bin")
    dx.numpy().reshape(-1).tofile("./input/input_dx.bin")
    atten_in.numpy().reshape(-1).tofile("./input/input_atten_in.bin")
    broadcasted_x_max.numpy().reshape(-1).tofile("./input/input_x_max.bin")
    broadcasted_x_sum.numpy().reshape(-1).tofile("./input/input_x_sum.bin")

    grad_q_golden, grad_k_golden, grad_v_golden, grad_pse_golden = tbackward(
        dx, q, k, v, pse, x_max, x_sum, atten_in, scale
    )

    grad_q_golden.numpy().reshape(-1).tofile("./output/output_grad_q_golden.bin")
    grad_k_golden.numpy().reshape(-1).tofile("./output/output_grad_k_golden.bin")
    grad_v_golden.numpy().reshape(-1).tofile("./output/output_grad_v_golden.bin")
    grad_pse_golden.numpy().reshape(-1).tofile("./output/output_grad_pse_golden.bin")

    # q.requires_grad = True
    # k.requires_grad = True
    # v.requires_grad = True
    # pse.requires_grad = True

    # output = tforward(q, k, v, pse, scale)
    # output[0].backward(dx)

    # grad_q = q.grad
    # grad_k = k.grad
    # grad_v = v.grad
    # grad_pse = pse.grad

    # data_compare(grad_q_golden.detach().float().numpy(), grad_q.float().numpy())
    # data_compare(grad_k_golden.detach().float().numpy(), grad_k.float().numpy())
    # data_compare(grad_v_golden.detach().float().numpy(), grad_v.float().numpy())
    # data_compare(grad_pse_golden.detach().float().numpy(), grad_pse.float().numpy())


if __name__ == "__main__":
    main()
