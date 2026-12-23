# -*- coding: utf-8 -*-
"""gn_patch —— MaisiGroupNorm3D 可逆猴补丁（Ascend NPU 解码优化）。

依据（算子级画像 + monai 1.6.2 源码核对，
monai/apps/generation/maisi/networks/autoencoderkl_maisi.py；
实测数字与口径见 docs/BENCHMARK.md §3/§4）:
  1) forward 逐组 fp32 物化 + ~10 碎核统计链（var/mean/sub/div/sqrt/expand/
     cast 各 26.6k 次/解码侧）——语义=标准 GroupNorm（biased var、eps 同位、
     in-place 仿射），与 F.group_norm 逐式等价; NPU native 路走融合核
     （扩散段 aclnnGroupNorm 侧证）。
  2) forward 尾部 _empty_cuda_cache(save_mem)——save_mem 默认 True, 经
     transfer shim 映射 NPU empty_cache = 每次 GN 后整池释放（26.6k 次/
     解码）, 画像 29 万次 Free/36.1s 的主源。

模式:
  orig            原路（不改任何行为）
  orig_noec       原路仅关 save_mem（隔离 empty_cache 独占份额）
  native16        fp16 快路: F.group_norm 直接吃 fp16（统计核内高精度）,
                  arm 时把 GN 仿射权重一次性降到 fp16（免逐调用转换分配）
  native16_noec   native16 + 全模块关 save_mem（合账=默认启用形态）
  lift32          fp32 抬升兜底: 整张一次 fp32 融合（数值最贴原路, 显存同
                  原路量级）
注: _empty_cuda_cache 在 GN 内部、MaisiResBlock、stage 容器三处逐块触发
（源码 L490/493/699/887）, 故关 save_mem 一律扫 model.modules() 全体带该
属性的模块, 不能只扫 GN 实例。
全部可逆（forward/属性还原）; 不改 monai 源码。
arm(model, mode) / disarm() —— model 传 autoencoder 即可（类级补丁+模块级属性）。
src/generation/pipeline.py 默认 arm native16_noec（MAISI_GN_OPT 旋钮, =0 走原路;
本模块与 pipeline 经 sys.modules 共享 _STATE——arm/disarm 全进程一致）。
"""

import torch
import torch.nn.functional as F

_STATE = {"mode": None, "orig_fwd": None, "cls": None, "save_mem": [], "params": []}


def _find_cls():
    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import (
        MaisiGroupNorm3D,
    )

    return MaisiGroupNorm3D


def _native16(self, input):
    out = F.group_norm(input, self.num_groups, self.weight, self.bias, self.eps)
    if out.dtype != input.dtype:  # autocast 环境保险
        out = out.to(input.dtype)
    return out


def _lift32(self, input):
    with torch.autocast(device_type="cuda", enabled=False):
        x = input.to(torch.float32) if input.dtype != torch.float32 else input
        w = None if self.weight is None else self.weight.to(torch.float32)
        b = None if self.bias is None else self.bias.to(torch.float32)
        out = F.group_norm(x, self.num_groups, w, b, self.eps)
    if self.norm_float16 and input.dtype == torch.float16:
        out = out.to(torch.float16)
    return out


def _gn_modules(model):
    cls = _STATE["cls"]
    return [m for m in model.modules() if isinstance(m, cls)]


def _sm_modules(model):
    """带 save_mem 属性的全模块（GN/ResBlock/stage 容器三处都逐块调
    _empty_cuda_cache, 只关一处会漏）。"""
    return [
        m
        for m in model.modules()
        if hasattr(m, "save_mem") and isinstance(getattr(m, "save_mem"), bool)
    ]


def arm(model, mode):
    """mode ∈ {orig, orig_noec, native16, native16_noec, lift32};
    幂等（重复 arm 先还原）。"""
    if _STATE["mode"] is not None:
        disarm()
    if mode not in ("orig", "orig_noec", "native16", "native16_noec", "lift32"):
        # 显式抛错而非 assert（python -O 会剥 assert, 非法模式将静默通过）
        raise ValueError(
            "mode 须为 orig/orig_noec/native16/native16_noec/"
            "lift32 之一, 收到 %r" % (mode,)
        )
    cls = _find_cls()
    _STATE["cls"] = cls
    _STATE["orig_fwd"] = cls.forward

    mods = _gn_modules(model)
    if mode in ("orig_noec", "native16_noec"):
        _STATE["save_mem"] = [(m, m.save_mem) for m in _sm_modules(model)]
        for m, _ in _STATE["save_mem"]:
            m.save_mem = False
    if mode in ("native16", "native16_noec"):
        cls.forward = _native16
        _STATE["params"] = []
        for m in mods:  # 仿射权重一次性 fp16（免逐调用转换分配）
            rec = (
                m,
                m.weight.dtype if m.weight is not None else None,
                m.bias.dtype if m.bias is not None else None,
            )
            _STATE["params"].append(rec)
            if m.weight is not None and m.weight.dtype != torch.float16:
                m.weight.data = m.weight.data.to(torch.float16)
            if m.bias is not None and m.bias.dtype != torch.float16:
                m.bias.data = m.bias.data.to(torch.float16)
    elif mode == "lift32":
        cls.forward = _lift32
    _STATE["mode"] = mode
    return len(mods)


def disarm():
    if _STATE["mode"] is None:
        return
    cls = _STATE["cls"]
    if _STATE["orig_fwd"] is not None:
        cls.forward = _STATE["orig_fwd"]
    for m, sm in _STATE["save_mem"]:
        m.save_mem = sm
    for m, wd, bd in _STATE["params"]:
        if m.weight is not None and m.weight.dtype != wd:
            m.weight.data = m.weight.data.to(wd)
        if m.bias is not None and bd is not None and m.bias.dtype != bd:
            m.bias.data = m.bias.data.to(bd)
    _STATE.update(
        {"mode": None, "orig_fwd": None, "cls": None, "save_mem": [], "params": []}
    )
