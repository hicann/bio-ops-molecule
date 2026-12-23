#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MAISI 3D CT 渲染入口（Ascend 910C / CUDA）。

输入: 132 类标签 NIfTI（与输出同网格）; 输出: CT NIfTI（HU）。
链路: 标签 → 8 位位平面条件 → ControlNet + 3D 潜扩散（RFlow）→ VAE 滑窗解码。
复用 src/generation/pipeline.py，GroupNorm 融合补丁随之默认启用
（MAISI_GN_OPT 控制，0 = 原路）。

用法:
  python scripts/render.py \
    --bundle models/maisi/maisi_ct_generative \
    --label examples/toy_label_512.nii.gz \
    --output-size 512 --spacing 1.0 \
    --steps 30 --seed 0 --sw-size 48 \
    --out outputs/toy_ct_512.nii.gz

注:
  - `--sw-size` 是潜空间滑窗（= 输出/4）。512³@1.0 单 die 64GB 级已验证主路为 48。
  - 昇腾环境无需 sitecustomize 注入: 本脚本自行加载 transfer_to_npu 兼容层
    （torch.cuda 字样透明映射 NPU）。
  - 不含患者数据; 冒烟用合成标签（scripts/make_toy_label.py）。
"""

import argparse
import os
import sys

import numpy as np
import SimpleITK as sitk

# 昇腾: 官方兼容层（无 torch_npu 时静默跳过, 行为同普通环境）
try:
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
except Exception:
    pass

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.generation.pipeline import MaisiPipeline  # noqa: E402


def _parse_tri(v, cast=int):
    parts = str(v).replace(",", "x").split("x")
    if len(parts) == 1:
        return (cast(parts[0]),) * 3
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"cannot parse triple: {v}")
    return tuple(cast(p) for p in parts)


def _peak_gb():
    for api in ("npu", "cuda"):
        m = getattr(torch, api, None)
        if m is None:
            continue
        try:
            return m.max_memory_allocated() / 1e9
        except Exception:
            continue
    return 0.0


def main():
    ap = argparse.ArgumentParser(description="MAISI 3D CT render")
    ap.add_argument("--bundle", required=True, help="models/maisi/maisi_ct_generative")
    ap.add_argument("--label", required=True, help="132-class label NIfTI")
    ap.add_argument("--out", required=True, help="output CT NIfTI")
    ap.add_argument("--output-size", default="256", help="256 or 512 (or 256x256x256)")
    ap.add_argument("--spacing", default="1.5", help="1.5 or 1.0 (or 1.0x1.0x1.0)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--sw-size", default="48", help="latent sliding-window roi, e.g. 48"
    )
    ap.add_argument("--sw-overlap", type=float, default=None)
    ap.add_argument(
        "--device",
        default=None,
        help="缺省自动（CUDA；NPU 经兼容层映射）; 也可显式 npu/npu:N",
    )
    a = ap.parse_args()

    device = a.device
    if device and device.startswith("npu"):
        device = "cuda" + device[3:]  # 兼容层下 cuda 字样即映射 NPU

    output_size = _parse_tri(a.output_size, int)
    spacing = _parse_tri(a.spacing, float)
    sw_size = _parse_tri(a.sw_size, int)

    label_img = sitk.ReadImage(a.label)
    spc = label_img.GetSpacing()
    if not np.allclose(spc, spacing, atol=1e-4):
        print(
            f"[warn] label spacing {spc} != --spacing {spacing}; 两者须一致"
            f"（条件张量取标签 spacing, 潜空间形状取 --spacing）"
        )

    pipe = MaisiPipeline.from_bundle(
        a.bundle,
        device=device,
        output_size=output_size,
        spacing=spacing,
        num_inference_steps=a.steps,
        sw_size=sw_size,
        sw_overlap=a.sw_overlap,
    )
    print(
        f"[device] {pipe.device}  latent {pipe.latent_shape}  "
        f"sw {pipe.sw_size}  overlap {pipe.sw_overlap}"
    )

    ct, _, tm = pipe.sample_from_label(label_img, seed=a.seed, return_time=True)

    out = sitk.GetImageFromArray(ct.astype(np.float32))
    out.CopyInformation(label_img)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    sitk.WriteImage(out, a.out)

    peak = _peak_gb()
    print(f"[done] {a.out}")
    print(
        f"       diffusion {tm['diffusion_s']:.1f}s, decode {tm['decode_s']:.1f}s, "
        f"peak {peak:.1f} GB, steps {a.steps}, seed {a.seed}, sw {pipe.sw_size}"
    )


if __name__ == "__main__":
    main()
