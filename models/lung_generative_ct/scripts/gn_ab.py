# -*- coding: utf-8 -*-
"""gn_ab —— MaisiGroupNorm3D 四组对照：原路 / 关 empty_cache / 原生融合 / 合账。

组（同进程同种子; 512³@1.0 sw48 steps30 seed0; 改动经 gn_patch 猴补丁,
全可逆）:
  A orig        原路基线（W 预热 + M 测量存 CT_A; 若给 --ref-ct, 应与历史
                基线渲染逐位同 = 跨进程同种子锚）
  B orig_noec   仅 save_mem=False（隔离 empty_cache 独占份额; 与 A 逐位同
                = 免费自检）
  C native16    F.group_norm 融合 + 权重一次性 fp16（W 预热 + M 测量存 CT_B
                + 解码画像——"改没改到点上以画像为准": var/empty_tensor 计数
                应塌缩; Free 属关释放（D 组）口径, C 组 save_mem 仍开、Free
                不塌属预期（Free −92% 复现走 op_profile.py --render 默认
                运行即 D 形态）; 对照 = op_profile.py --render 的解码画像
                prof_render_decode.json（原路口径须 MAISI_GN_OPT=0）,
                经 --ref-profile 传入）
  D native16_noec  C+全模块关 save_mem（M; 合账=默认形态; 与 C 逐位同自检;
                empty_cache 触发点=GN/ResBlock/stage 三处故 noec 全模块扫）
分解: A−B=释放份额; A−C=GN 循环份额; A−D=合账。
工程判据（910C 单 die, baseline decode ~69.5s）: decode_s ≤55 放行 / >62 停;
CT MAE ≤2HU 放行 / 2-10 复查 / >10 停; 峰值显存记录不设门。
用法: python -X utf8 scripts/gn_ab.py --selftest | --ab
  --selftest 为 CPU 数值/语义自检（不需 NPU）; --ab 需昇腾环境 + bundle 权重。
  --ab 可配 --label --ckpt --bundle --out --ref-ct --ref-profile。
"""

import argparse
import json
import os
import sys
import time

import numpy as np

# 昇腾: 官方兼容层（无 torch_npu 时静默跳过, 行为同普通环境）
try:
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_PKG_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _PKG_ROOT)

OUT_DIR = "outputs/gn_ab"
LABEL = "examples/toy_label_512.nii.gz"  # 可用 scripts/make_toy_label.py 生成
CKPT = None  # 可选: 微调 ControlNet ckpt; None = base 权重
BUNDLE = "models/maisi/maisi_ct_generative"
STEPS = 30
SW = 48
SEED = 0
REF_CT = None  # 可选: 历史基线 CT（--ref-ct, 逐位同锚检查）
REF_PROFILE = None  # 可选: 解码画像 json（--ref-profile, 算子计数对照）

_ARM_ORDER = [
    ("A orig", "orig", True),
    ("B orig_noec", "orig_noec", False),
    ("C native16", "native16", True),
    ("D native16_noec", "native16_noec", False),
]


def _log(msg):
    print("[GNAB] " + msg, flush=True)


# ---------- 数值/语义自检（CPU, 不碰 NPU） ----------


def cmd_selftest():
    import torch
    from monai.apps.generation.maisi.networks.autoencoderkl_maisi import (
        MaisiGroupNorm3D,
    )
    import gn_patch as P

    torch.manual_seed(0)
    cases = [
        # (C, g, dims, dtype, norm_float16) —— 解码运行时形态 + fp32 形态
        (16, 4, (8, 8, 8), torch.float16, True),
        (16, 4, (8, 8, 8), torch.float32, False),
    ]
    ok = True
    for C, g, dims, dtype, nf16 in cases:
        m = MaisiGroupNorm3D(
            num_groups=g,
            num_channels=C,
            eps=1e-5,
            affine=True,
            norm_float16=nf16,
            save_mem=True,
        )
        holder = torch.nn.ModuleList([m])
        x = torch.randn(1, C, *dims).to(dtype)
        with torch.no_grad():
            y_ref = m(x.clone()).clone()
            if dtype == torch.float16:
                n = P.arm(holder, "native16")
                y_nat = m(x.clone())
                P.disarm()
                d = (y_nat.float() - y_ref.float()).abs().max().item()
                lim = 0.05
                _log(
                    "selftest native16 fp16/nf16=True: max|d|=%.4g lim=%g "
                    "(mods=%d) %s" % (d, lim, n, "PASS" if d <= lim else "FAIL")
                )
                ok &= d <= lim
                # dtype 保持
                ok &= y_nat.dtype == y_ref.dtype
            n = P.arm(holder, "lift32")
            y_lift = m(x.clone())
            P.disarm()
            d2 = (y_lift.float() - y_ref.float()).abs().max().item()
            lim2 = 5e-3 if dtype == torch.float16 else 1e-4
            _log(
                "selftest lift32 %s: max|d|=%.4g lim=%g %s"
                % (dtype, d2, lim2, "PASS" if d2 <= lim2 else "FAIL")
            )
            ok &= d2 <= lim2
            # 还原完整性: 再跑原路应逐位同
            y_back = m(x.clone())
            same = bool((y_back == y_ref).all())
            _log(
                "selftest disarm restore: bitident=%s %s"
                % (same, "PASS" if same else "FAIL")
            )
            ok &= same
    _log("selftest %s" % ("ALL_PASS" if ok else "HAS_FAIL"))
    return 0 if ok else 1


# ---------- 解码画像（仅融合组, 复用 op_profile 聚合器） ----------


def _wrap_inferer_call(prof):
    import monai.inferers as mi

    cls = mi.SlidingWindowInferer
    orig = cls.__call__

    def _call(self, *a, **kw):
        prof.__enter__()
        try:
            return orig(self, *a, **kw)
        finally:
            prof.__exit__(None, None, None)

    cls.__call__ = _call

    def restore():
        cls.__call__ = orig

    return restore


def _dump_trace(prof, tag, out_dir):
    from op_profile import _agg_trace

    path = os.path.join(out_dir, tag + "_trace.json")
    prof.export_chrome_trace(path)  # CANN 侧 ~20s 固定开销
    ev_n, rows, cat_tot = _agg_trace(path)
    rec = {
        "tag": tag,
        "x_events": ev_n,
        "cat_total_s": {
            k: round(v / 1e6, 3)
            for k, v in sorted(cat_tot.items(), key=lambda kv: -kv[1])
        },
        "ops_top": [
            {
                "cat": r["cat"],
                "op": r["op"][:120],
                "count": r["count"],
                "dur_s": round(r["dur_total_us"] / 1e6, 3),
            }
            for r in rows[:60]
        ],
    }
    with open(os.path.join(out_dir, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    _log(
        "%s profile: x_events=%d top5=%s"
        % (
            tag,
            ev_n,
            [
                (r["cat"], r["op"][:36], r["count"], round(r["dur_total_us"] / 1e6, 2))
                for r in rows[:5]
            ],
        )
    )
    return rec


# ---------- A/B 主链 ----------


def cmd_ab(
    label=LABEL,
    ckpt=CKPT,
    bundle=BUNDLE,
    out_dir=OUT_DIR,
    ref_ct=REF_CT,
    ref_profile=REF_PROFILE,
):
    import SimpleITK as sitk
    import torch
    import src.generation.pipeline as pl  # noqa: F401
    from src.generation.pipeline import MaisiPipeline
    import gn_patch as P

    os.makedirs(out_dir, exist_ok=True)
    pipe = MaisiPipeline.from_bundle(
        bundle,
        output_size=(512, 512, 512),
        spacing=(1.0, 1.0, 1.0),
        num_inference_steps=STEPS,
        controlnet_ckpt=ckpt if ckpt and os.path.exists(ckpt) else None,
        sw_size=(SW, SW, SW),
    )
    label_img = sitk.ReadImage(label)

    arms = {}
    arrays = {}
    prof_rec = None
    for name, mode, warm in _ARM_ORDER:
        n_mods = P.arm(pipe.autoencoder, mode)
        profile_this = mode == "native16"  # 仅融合组挂解码画像
        restore_hook = None
        if warm:  # 预热（剥编译; 同算子集组跳过）
            t0 = time.time()
            pipe.sample_from_label(label_img, seed=SEED)
            _log("%s warmup %.1fs（gn_mods=%d）" % (name, time.time() - t0, n_mods))
        try:
            torch.npu.reset_peak_memory_stats()
        except Exception:
            pass
        prof = None
        if profile_this:
            from op_profile import _mk_profiler

            prof = _mk_profiler()
            restore_hook = _wrap_inferer_call(prof)
        t0 = time.time()
        ct, _, tm = pipe.sample_from_label(label_img, seed=SEED, return_time=True)
        wall = time.time() - t0
        try:
            peak = round(torch.npu.max_memory_allocated() / 1e9, 2)
        except Exception:
            peak = None
        arms[mode] = {
            "arm": name,
            "mode": mode,
            "diffusion_s": round(tm.get("diffusion_s", float("nan")), 2),
            "decode_s": round(tm.get("decode_s", float("nan")), 2),
            "wall_s": round(wall, 1),
            "peak_gb": peak,
            "profiled": bool(profile_this),
        }
        arrays[mode] = ct
        _log(
            "%s measured: diffusion %.1fs decode %.1fs wall %.1fs peak %s"
            % (
                name,
                tm.get("diffusion_s", float("nan")),
                tm.get("decode_s", float("nan")),
                wall,
                peak,
            )
        )
        if mode in ("orig", "native16"):  # 存 A/C 两锚
            img = sitk.GetImageFromArray(ct.astype(np.float32))
            img.CopyInformation(label_img)
            p = os.path.join(out_dir, "ct_%s.nii.gz" % mode)
            sitk.WriteImage(img, p)
            arms[mode]["ct_saved"] = p
        if restore_hook is not None:
            restore_hook()
            prof_rec = _dump_trace(prof, "gnab_decode_native16", out_dir)
        P.disarm()

    # ---- 判读 ----
    num = {
        "b_vs_a_bitident": bool((arrays["orig_noec"] == arrays["orig"]).all()),
        "d_vs_c_bitident": bool((arrays["native16_noec"] == arrays["native16"]).all()),
    }
    try:
        a = arrays["orig"].astype(np.float64)
        c = arrays["native16"].astype(np.float64)
        d = np.abs(a - c)
        num["c_vs_a_mae_hu"] = round(float(d.mean()), 3)
        num["c_vs_a_max_hu"] = round(float(d.max()), 1)
        num["pct_vox_gt10hu"] = round(float((d > 10).mean() * 100), 4)
        num["pct_vox_gt50hu"] = round(float((d > 50).mean() * 100), 4)
    except Exception as exc:
        num["error"] = repr(exc)
    if ref_ct and os.path.exists(ref_ct):
        try:
            b = sitk.GetArrayFromImage(sitk.ReadImage(ref_ct))
            num["a_vs_ref_bitident"] = bool((arrays["orig"] == b).all())
        except Exception as exc:
            num["a_vs_ref_err"] = repr(exc)

    delta = {}
    if ref_profile and os.path.exists(ref_profile) and prof_rec is not None:
        with open(ref_profile, encoding="utf-8") as f:
            ref_prof = json.load(f)

        def _cnt(prof_json, opkey):
            for r in prof_json.get("ops_top", []):
                if opkey in r["op"]:
                    return r["count"]
            return 0

        for key in (
            "aten::var",
            "empty_tensor",
            "Free",
            "Computing",
            "aclnnVarCorrection",
        ):
            delta[key] = [_cnt(ref_prof, key), _cnt(prof_rec, key)]
        delta["x_events"] = [ref_prof.get("x_events"), prof_rec.get("x_events")]
        _log(
            "profile_delta ref→patched (var/empty/Free/Computing): %s"
            % (json.dumps(delta, ensure_ascii=False))
        )

    summary = {
        "config": {
            "label": label,
            "steps": STEPS,
            "sw": SW,
            "seed": SEED,
            "ckpt": "ft" if ckpt and os.path.exists(ckpt) else "base",
        },
        "arms": arms,
        "numerics": num,
        "profile_delta_ref_to_patched": delta,
    }
    with open(os.path.join(out_dir, "gn_ab_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    _log(
        "summary_saved %s numerics=%s"
        % (
            os.path.join(out_dir, "gn_ab_summary.json"),
            json.dumps(num, ensure_ascii=False),
        )
    )


def main():
    ap = argparse.ArgumentParser(
        description="MaisiGroupNorm3D 四组对照 (GroupNorm 优化验证)"
    )
    ap.add_argument(
        "--selftest", action="store_true", help="CPU 数值/语义自检 (不需 NPU)"
    )
    ap.add_argument("--ab", action="store_true", help="四组对照 (需昇腾环境)")
    ap.add_argument("--label", default=LABEL, help="条件标签 nii (512³@1.0)")
    ap.add_argument(
        "--ckpt",
        default=CKPT,
        help="可选: 微调 ControlNet ckpt; 缺省走 bundle base 权重",
    )
    ap.add_argument("--bundle", default=BUNDLE)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument(
        "--ref-ct", default=REF_CT, help="可选: 历史基线 CT, 与 A 组（原路）逐位同检查"
    )
    ap.add_argument(
        "--ref-profile",
        default=REF_PROFILE,
        help="可选: op_profile 解码画像 json, 算子计数对照",
    )
    args = ap.parse_args()
    if args.selftest:
        sys.exit(cmd_selftest())
    elif args.ab:
        cmd_ab(
            label=args.label,
            ckpt=args.ckpt,
            bundle=args.bundle,
            out_dir=args.out,
            ref_ct=args.ref_ct,
            ref_profile=args.ref_profile,
        )
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
