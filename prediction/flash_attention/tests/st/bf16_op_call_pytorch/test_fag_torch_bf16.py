# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import argparse
import os

import numpy as np
import torch
import torch_npu

torch.npu.set_device(0)
device = torch.device("npu:0")
os.makedirs("./input", exist_ok=True)
os.makedirs("./output", exist_ok=True)


def load_tensor_from_bf16(file_path, shape):
    data = np.fromfile(file_path, dtype=np.uint16).reshape(shape)
    tensor = torch.from_numpy(data).view(torch.bfloat16)
    return tensor.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=int, default=1)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--s1", type=int, default=4)
    parser.add_argument("--s2", type=int, default=None)
    parser.add_argument("--d", type=int, default=16)
    parser.add_argument("--scale", type=float, default=0.7)
    args = parser.parse_args()

    b, n, sq, skv = args.b, args.n, args.s1, (args.s2 or args.s1)
    d, scale = args.d, args.scale

    # # Normalize dtype
    # dtype_map = {
    #     'f32': (np.float32, torch.float32),
    #     'float32': (np.float32, torch.float32),
    #     'f16': (np.float16, torch.float16),
    #     'float16': (np.float16, torch.float16),
    #     'bf16': (np.uint16, torch.bfloat16),
    #     'bfloat16': (np.uint16, torch.bfloat16)
    # }
    # np_dtype, torch_dtype = dtype_map[dtype_str]

    np_dtype = np.uint16
    torch_dtype = torch.bfloat16

    print(f"Loading inputs: B={b}, N={n}, S1={sq}, S2={skv}, D={d}")

    # # Load all inputs from ./input/
    # q = load_tensor_from_bf16("./input/input_q.bin", (b, n, sq, d)).requires_grad_(True)
    # k = load_tensor_from_bf16("./input/input_k.bin", (b, n, skv, d)).requires_grad_(True)
    # v = load_tensor_from_bf16("./input/input_v.bin", (b, n, skv, d)).requires_grad_(True)
    # pse = load_tensor_from_bf16("./input/input_pse.bin", (1, n, sq, skv)).requires_grad_(True)
    # dx = load_tensor_from_bf16("./input/input_dx.bin", (b, n, sq, d)).requires_grad_(False)

    # # Load mask: uint8 [s1, s2] -> convert to torch.uint8
    # mask_uint8 = np.fromfile("./input/input_mask.bin", dtype=np.uint8).reshape(sq, skv)
    # mask = torch.from_numpy(mask_uint8).to(torch.uint8).to(device)

    # torch.load and to devices
    # q = torch.load("./input/input_q.pt").requires_grad_(True).to(device)
    # k = torch.load("./input/input_k.pt").requires_grad_(True).to(device)
    # v = torch.load("./input/input_v.pt").requires_grad_(True).to(device)
    # pse = torch.load("./input/input_pse.pt").requires_grad_(True).to(device)
    # dx = torch.load("./input/input_dx.pt").requires_grad_(False).to(device)
    q = torch.load("./input/input_q.pt").to(device).requires_grad_(True)
    k = torch.load("./input/input_k.pt").to(device).requires_grad_(True)
    v = torch.load("./input/input_v.pt").to(device).requires_grad_(True)
    pse = torch.load("./input/input_pse.pt").to(device).requires_grad_(True)
    dx = torch.load("./input/input_dx.pt").to(device).requires_grad_(False)
    mask = torch.load("./input/input_mask.pt").to(device)

    # Check if mask is all ones (i.e., no mask)
    if torch.all(mask == 1):
        atten_mask = None
    else:
        atten_mask = mask

    # Forward on NPU
    if atten_mask is not None:
        output = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            head_num=n,
            input_layout="BNSD",
            pse=pse,
            scale=scale,
            atten_mask=atten_mask,
        )[0]
    else:
        output = torch_npu.npu_fusion_attention(
            q, k, v, head_num=n, input_layout="BNSD", pse=pse, scale=scale
        )[0]

    assert output.shape == dx.shape

    # Backward
    output.backward(dx)

    # Save computed gradients
    for name, tensor in [("q", q), ("k", k), ("v", v), ("pse", pse)]:
        grad = tensor.grad
        if grad is not None:
            grad_cpu = grad.cpu().detach()  # device to cpu
            grad_cpu = grad_cpu.to(torch.float32)
            # grad_cpu.numpy().tofile(f"./output/output_d{name}.bin")
            torch.save(grad_cpu, f"./output/output_d{name}.pt")
        else:
            print(f"Warning: {name}.grad is None")

    print("NPU test completed. Gradients saved to ./output/")


if __name__ == "__main__":
    for i in range(2):
        main()
