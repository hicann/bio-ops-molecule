# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#!/usr/bin/python3
# -*- coding:utf-8 -*-
import argparse
import os

import numpy as np
import torch


def tsoftmax(x):
    """自定义softmax实现 防止数值溢出"""
    x_max = torch.max(x, dim=-1, keepdims=True)[0]
    x_sub = x.sub(x_max)
    y = torch.exp(x_sub)
    x_sum = y.sum(dim=-1, keepdims=True)
    ans = y.div(x_sum)
    return ans, x_max, x_sum


def apply_mask_to_qk(qk, mask, dtype, device):
    """
    将mask应用于qk矩阵(核心修正: 1屏蔽、0保留)
    参数：
        qk: [B, N, S1, S2] 注意力分数矩阵
        mask: [S1, S2] / [B, N, S1, S2] 掩码矩阵(1=屏蔽, 0=保留)
        dtype: qk的数据类型
        device: 计算设备
    返回：
        masked_qk: 应用掩码后的注意力分数矩阵
    """
    if mask is None:
        return qk

    # 强制转换为bool类型，确保1→True（屏蔽）、0→False（保留）
    mask = mask.to(dtype=torch.bool, device=device)

    # 扩展2D mask到4D [1,1,S1,S2]，适配qk的维度
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)

    # 广播mask到qk的形状（B, N, S1, S2）
    mask = mask.broadcast_to(qk.shape)

    # 定义极大负数（屏蔽位置设为该值，softmax后趋近于0）
    large_neg = torch.tensor(-1e4, dtype=dtype, device=device)

    # 核心逻辑：mask=True（1）→ 设为large_neg（屏蔽）；mask=False（0）→ 保留qk（参与计算）
    return torch.where(mask, large_neg, qk)


def tforward(q, k, v, pse, scale, mask):
    """注意力前向计算"""
    # 计算Q*K^T + PSE
    qk = torch.matmul(q, k.permute(0, 1, 3, 2)) + pse  # [B, N, S1, S2]
    # 应用掩码（核心修正）
    qk = apply_mask_to_qk(qk, mask, q.dtype, q.device)
    # 缩放注意力分数
    qk = qk.mul(scale)
    # 自定义softmax
    softmax_res, x_max, x_sum = tsoftmax(qk)
    # 计算最终注意力输出
    y = torch.matmul(softmax_res, v)
    return y, softmax_res, x_max, x_sum


def tbackward(dx, q, k, v, pse, scale, mask):
    """注意力反向梯度计算(同步适配修正后的mask逻辑)"""
    # 1. 重建masked logits（和前向保持一致的mask逻辑）
    qk = torch.matmul(q, k.permute(0, 1, 3, 2)) + pse  # [B, N, S1, S2]
    qk = apply_mask_to_qk(qk, mask, q.dtype, q.device)
    qk = qk.mul(scale)

    # 2. 重新计算softmax输出p
    x_max = torch.max(qk, dim=-1, keepdim=True)[0]
    exp_x = torch.exp(qk - x_max)
    x_sum = exp_x.sum(dim=-1, keepdim=True)
    p = exp_x / x_sum  # [B, N, S1, S2]

    # 3. 计算P的梯度
    dp = torch.matmul(dx, v.permute(0, 1, 3, 2))  # [B, N, S1, S2]

    # 4. Softmax反向传播
    softmax_sum = (p * dp).sum(dim=-1, keepdims=True)  # [B, N, S1, 1]
    ds = p * (dp - softmax_sum)  # [B, N, S1, S2]

    # 5. 计算Q、K、V的梯度
    dv = torch.matmul(p.permute(0, 1, 3, 2), dx)  # [B, N, S2, D]
    dq = torch.matmul(ds, k) * scale  # [B, N, S1, D]
    dk = torch.matmul(ds.permute(0, 1, 3, 2), q) * scale  # [B, N, S2, D]

    # 6. 计算PSE的梯度（适配广播维度）
    dpse = ds.clone()
    for dim in range(pse.ndim):
        if pse.shape[dim] == 1 and ds.shape[dim] > 1:
            dpse = dpse.sum(dim=dim, keepdim=True)
    dpse = dpse * scale

    return dq, dk, dv, dpse


def main():
    """主函数: 生成输入数据、计算golden梯度并保存"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=int, default=1, help="batch size")
    parser.add_argument("--n", type=int, default=4, help="number of heads")
    parser.add_argument("--s1", type=int, default=4, help="sequence length of query")
    parser.add_argument(
        "--s2", type=int, default=None, help="sequence length of key/value (default=s1)"
    )
    parser.add_argument("--d", type=int, default=16, help="head dimension")
    parser.add_argument(
        "--scale", type=float, default=0.7, help="attention scale factor"
    )
    # parser.add_argument('--dtype', type=str, default='f32', choices=['f32', 'f16', 'bf16'], help="data type")
    parser.add_argument(
        "--mask_type",
        type=str,
        default="none",
        choices=["none", "causal", "random"],
        help="mask type",
    )
    args = parser.parse_args()

    # 解析参数
    b, n, sq, skv = args.b, args.n, args.s1, (args.s2 or args.s1)
    d, scale, mask_type = args.d, args.scale, args.mask_type

    print(
        f"Generating golden data: B={b}, N={n}, S1={sq}, S2={skv}, D={d}, mask={mask_type}"
    )

    # 创建输入/输出目录
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    def save_tensor(tensor, path):
        """保存tensor到二进制文件"""
        if tensor.dtype == torch.bfloat16:
            tensor.cpu().view(torch.uint16).numpy().tofile(path)
        else:
            tensor.cpu().numpy().tofile(path)

    # 固定随机种子，保证结果可复现
    torch.manual_seed(42)

    # 生成输入张量
    q = torch.randn(b, n, sq, d, dtype=torch.bfloat16)
    k = torch.randn(b, n, skv, d, dtype=torch.bfloat16)
    v = torch.randn(b, n, skv, d, dtype=torch.bfloat16)
    pse = torch.randn(1, n, sq, skv, dtype=torch.bfloat16)
    dx = torch.randn(b, n, sq, d, dtype=torch.bfloat16)

    # === 生成掩码（核心修正：1=屏蔽，0=保留）===
    if mask_type == "none":
        mask = None
        mask_uint8 = np.zeros((sq, skv), dtype=np.uint8)  # 全部参与计算（0）
    elif mask_type == "causal":
        assert sq == skv, "Causal mask requires s1 == s2"
        # 因果掩码：上三角=1（屏蔽），下三角=0（保留）
        mask_bool = ~torch.tril(torch.ones(sq, skv, dtype=torch.bool))  # 取反关键！
        mask = mask_bool
        mask_uint8 = mask_bool.numpy().astype(np.uint8)
    elif mask_type == "random":
        # 随机掩码：30%概率=1（屏蔽），70%概率=0（保留）
        mask_bool = torch.rand(sq, skv) <= 0.3
        mask = mask_bool
        mask_uint8 = mask_bool.numpy().astype(np.uint8)
    else:
        mask = None
        mask_uint8 = np.zeros((sq, skv), dtype=np.uint8)

    # # 保存输入数据
    # save_tensor(q, "./input/input_q.bin")
    # save_tensor(k, "./input/input_k.bin")
    # save_tensor(v, "./input/input_v.bin")
    # save_tensor(pse, "./input/input_pse.bin")
    # save_tensor(dx, "./input/input_dx.bin")
    # mask_uint8.tofile("./input/input_mask.bin")

    # torch.save
    torch.save(q, "./input/input_q.pt")
    torch.save(k, "./input/input_k.pt")
    torch.save(v, "./input/input_v.pt")
    torch.save(pse, "./input/input_pse.pt")
    torch.save(dx, "./input/input_dx.pt")
    mask_uint8 = torch.from_numpy(mask_uint8)
    torch.save(mask_uint8, "./input/input_mask.pt")

    # 前向计算, 适配低精度类型，先转 bf16 -> float32 计算再保存
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    v = v.to(torch.float32)
    pse = pse.to(torch.float32)
    dx = dx.to(torch.float32)

    atten_out, _, _, _ = tforward(q, k, v, pse, scale, mask)
    grad_q, grad_k, grad_v, grad_pse = tbackward(dx, q, k, v, pse, scale, mask)

    # # 保存为float32格式
    # grad_q.numpy().astype(np.float32).tofile("./output/output_grad_q_golden.bin")
    # grad_k.numpy().astype(np.float32).tofile("./output/output_grad_k_golden.bin")
    # grad_v.numpy().astype(np.float32).tofile("./output/output_grad_v_golden.bin")
    # grad_pse.numpy().astype(np.float32).tofile("./output/output_grad_pse_golden.bin")

    # torch.save float32
    torch.save(grad_q, "./output/output_grad_q_golden.pt")
    torch.save(grad_k, "./output/output_grad_k_golden.pt")
    torch.save(grad_v, "./output/output_grad_v_golden.pt")
    torch.save(grad_pse, "./output/output_grad_pse_golden.pt")

    print("Golden data generated successfully!")


if __name__ == "__main__":
    main()
