# -*- coding: utf-8 -*-
"""attention 分支探针 + 种子噪声 CPU 确证（昇腾容器内运行）.

目的（三种可能结局: 无回退 / 小形状融合大形状 math / 全 math）:
  1) 渲染链里 F.scaled_dot_product_attention 的实际调用形状统计
     （bundle 三个网络 use_flash_attention=true → monai SABlock/CrossAttentionBlock → SDPA；
      源码级确认调用点均为 kwargs 形态，猴补丁 torch.nn.functional.scaled_dot_product_attention 全覆盖）
  2) 每个唯一形状的后端行为判定: 原始 SDPA vs 手写 math(einsum+softmax) 计时比
     + 峰值显存差（L×L 注意力矩阵是否物化 = math 回退的物证）
     + torch.nn.attention.sdpa_kernel 三后端枚举试放（ok/报错文案均是证据）
  3) 噪声跨平台确定性: pipeline.py 噪声行 randn 无 device 参数 = CPU 生成；
     就地两次同种子等值 + sha256(fp16) 哈希供跨环境 torch 对照
运行（工作目录=包根; 步数可用环境变量 ATTN_PROBE_STEPS 调, 默认 3 步快探）:
  python -X utf8 scripts/attn_probe.py [--label examples/toy_label_512.nii.gz]
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter

import SimpleITK as sitk

# 昇腾: 官方兼容层（无 torch_npu 时静默跳过, 行为同普通环境）
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
except Exception:
    pass

import torch
import torch.nn.functional as F

# src 在包根下, 先入 sys.path 再导入（顺序必要, E402 豁免）
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)  # 包根 (src/ 在其下)
sys.path.insert(0, _ROOT)

from src.generation.pipeline import MaisiPipeline  # noqa: E402

ap = argparse.ArgumentParser(description="attention 分支探针")
ap.add_argument(
    "--label", default="examples/toy_label_512.nii.gz", help="条件标签 nii (512³@1.0)"
)
ap.add_argument(
    "--ckpt", default=None, help="可选: 微调 ControlNet ckpt; 缺省走 bundle base 权重"
)
ap.add_argument("--bundle", default="models/maisi/maisi_ct_generative")
ap.add_argument("--out", default="outputs/attn_probe.json")
args = ap.parse_args()

STEPS = int(os.environ.get("ATTN_PROBE_STEPS", "3"))
OUT_JSON = args.out

report = {"torch": torch.__version__, "steps": STEPS, "sw": 48, "output_size": 512}
try:
    import torch_npu

    report["torch_npu"] = torch_npu.__version__
except Exception as e:  # pragma: no cover
    report["torch_npu"] = f"import fail: {e}"

_npu = getattr(torch, "npu", None)
dev = (
    torch.device("npu")
    if (_npu is not None and _npu.is_available())
    else torch.device("cpu")
)
report["device"] = str(dev)
print(
    f"[ATTN]torch {report['torch']} npu {report.get('torch_npu')} device {dev} steps {STEPS}"
)

ckpt = args.ckpt
if ckpt and not os.path.exists(ckpt):
    print(f"[ATTN]warn: {ckpt} 缺失 -> base controlnet")
    ckpt = None

pipe = MaisiPipeline.from_bundle(
    args.bundle,
    output_size=(512, 512, 512),
    spacing=(1.0, 1.0, 1.0),
    num_inference_steps=STEPS,
    controlnet_ckpt=ckpt,
    sw_size=(48, 48, 48),
)

ls = [int(v) for v in pipe.latent_shape]
print(f"[ATTN]latent_shape {ls}")

# ---- 1. 噪声 CPU 确证（就地两次 + 跨平台哈希出口） ----
torch.manual_seed(0)
a = torch.randn([1] + ls)
torch.manual_seed(0)
b = torch.randn([1] + ls)
inproc = bool(torch.equal(a, b))
noise_sha = hashlib.sha256(a.half().numpy().tobytes()).hexdigest()[:16]
print(
    f"[ATTN]noise_cpu inproc_deterministic={inproc} sha16_fp16={noise_sha} shape={[1] + ls}"
)
report["noise"] = {
    "inproc_deterministic": inproc,
    "sha16_fp16": noise_sha,
    "shape": [1] + ls,
}
del a, b

# ---- 2. SDPA 猴补丁（仅渲染期挂载） ----
orig_sdpa = F.scaled_dot_product_attention
calls = []


def probe_sdpa(*args, **kw):
    q = args[0] if args else kw.get("query")
    if q is not None:
        calls.append(
            {
                "shape": list(q.shape),
                "dtype": str(q.dtype),
                "scale": float(kw.get("scale") or 1.0),
                "causal": bool(kw.get("is_causal", False)),
                "has_mask": kw.get("attn_mask", None) is not None,
            }
        )
    return orig_sdpa(*args, **kw)


F.scaled_dot_product_attention = probe_sdpa
t_all = time.time()
img = sitk.ReadImage(args.label)
ct, _, tm = pipe.sample_from_label(img, seed=0, return_time=True)
render_s = time.time() - t_all
F.scaled_dot_product_attention = orig_sdpa
print(
    f"[ATTN]render done: diffusion {tm.get('diffusion_s', -1):.1f}s decode {tm.get('decode_s', -1):.1f}s "
    f"total {render_s:.1f}s sdpa_calls {len(calls)}"
)
report["render"] = {
    "diffusion_s": tm.get("diffusion_s"),
    "decode_s": tm.get("decode_s"),
    "total_s": round(render_s, 1),
    "sdpa_total_calls": len(calls),
}

# ---- 3. 唯一形状汇总 + 后端行为判定 ----


def sync():
    try:
        torch.npu.synchronize()
    except Exception:
        pass


def bench(fn, iters=20, warm=3):
    for _ in range(warm):
        fn()
    sync()
    t = time.time()
    for _ in range(iters):
        fn()
    sync()
    return (time.time() - t) / iters


def math_attn(q, k, v, scale):
    att = torch.einsum("bhld,bhmd->bhlm", q, k) * scale
    att = att.softmax(dim=-1)
    return torch.einsum("bhlm,bhmd->bhld", att, v)


def try_backends(q, k, v, scale):
    """三后端枚举试放: ok/报错文案都是证据; 输出与无限制参照比 allclose."""
    res = {}
    try:
        from torch.nn.attention import sdpa_kernel, SDPBackend
    except Exception as e:
        return {"import": f"unavailable: {e}"}
    ref = orig_sdpa(q, k, v, scale=scale)
    sync()
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"):
        try:
            be = getattr(SDPBackend, name)
            try:
                ctx = sdpa_kernel([be])
            except Exception:
                ctx = sdpa_kernel({be})
            with ctx:
                o = orig_sdpa(q, k, v, scale=scale)
                sync()
            same = bool(torch.allclose(o.float(), ref.float(), atol=2e-2))
            res[name] = f"ok, out_match_ref={same}"
        except Exception as e:
            res[name] = f"ERR {type(e).__name__}: {str(e)[:90]}"
    return res


uniq = Counter((tuple(c["shape"]), c["dtype"], c["scale"]) for c in calls)
results = []
for (shape, dtype, scale), cnt in sorted(uniq.items(), key=lambda x: -x[1]):
    B, H, L, D = shape
    dt = torch.float16 if "float16" in dtype else torch.float32
    att_bytes = B * H * L * L * dt.itemsize
    ent = {
        "shape": list(shape),
        "dtype": dtype,
        "scale": scale,
        "calls": cnt,
        "att_mat_MB": round(att_bytes / 1e6, 1),
    }
    try:
        q = torch.randn(B, H, L, D, dtype=dt, device=dev)
        k = torch.randn(B, H, L, D, dtype=dt, device=dev)
        v = torch.randn(B, H, L, D, dtype=dt, device=dev)
        sync()
        t_orig = bench(lambda: orig_sdpa(q, k, v, scale=scale))
        ent["sdpa_ms"] = round(t_orig * 1000, 3)
        if att_bytes < 6e9:  # math 参照可行才跑（防 L×L 物化 OOM）
            t_math = bench(lambda: math_attn(q, k, v, scale))
            ent["math_ms"] = round(t_math * 1000, 3)
            if t_math > 0:
                ent["ratio_orig_vs_math"] = round(t_orig / t_math, 2)
            with torch.no_grad():
                o1 = orig_sdpa(q, k, v, scale=scale)
                o2 = math_attn(q, k, v, scale=scale)
            ent["out_max_diff"] = round(float((o1.float() - o2.float()).abs().max()), 6)
        # 峰值差: L×L 是否物化（math 回退的显存物证）
        try:
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()
            base = torch.npu.memory_allocated()
            _ = orig_sdpa(q, k, v, scale=scale)
            sync()
            delta = torch.npu.max_memory_allocated() - base
            ent["peak_delta_MB"] = round(delta / 1e6, 1)
            ent["materialized_guess"] = (
                "math(L*L物化)" if delta > 0.5 * att_bytes else "fused(无L*L)"
            )
        except Exception as e:
            ent["peak_delta_MB"] = f"n/a {type(e).__name__}"
        ent["backends"] = try_backends(q, k, v, scale)
        q = k = v = None  # 释放引用（del 会让上方 lambda 引用被静态判未定义）
    except Exception as e:
        ent["bench_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    results.append(ent)
    print(f"[ATTN]shape {list(shape)} x{cnt}: {json.dumps(ent, ensure_ascii=False)}")

report["uniq_shapes"] = results
os.makedirs(os.path.dirname(OUT_JSON) or ".", exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=1)
print(f"[ATTN]json -> {OUT_JSON}")
print("[ATTN]ALL_DONE")
