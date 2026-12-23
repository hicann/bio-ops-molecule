# -*- coding: utf-8 -*-
"""op_profile —— 算子级 profiling：TS lung_vessels + 渲染扩散/解码分段。

目标: 把"时间花在哪"定量到算子级（Top-N 算子清单, json+文本表, 落
outputs/profile/）。两段:
  --ts     TotalSegmentator lung_vessels（可选重依赖, 需自行安装
           TotalSegmentator; 输入 CT 经 --ts-input 传入）;
  --render MAISI 渲染（512³@1.0 sw48 steps30 seed0）, 扩散/解码分两画像窗。
           注: 渲染默认启用 GroupNorm 融合补丁（MAISI_GN_OPT, 见
           scripts/gn_patch.py）; 要画原路基线画像（Free/碎核计数）,
           先 MAISI_GN_OPT=0 再运行。

方法: torch_npu.profiler——实测（torch_npu 2.10）profile 对象无 key_averages/
      table（与 torch 非同构），提取走 export_chrome_trace + 进程内聚合;
      chrome trace 顶层是裸事件数组（非 {"traceEvents":[…]}）, 兼容两形态。
  --ts     : 预热 1 次（剥 CANN 首跑编译）→ 画像 1 次（模型重载会计入,
             属 python_api 逐调用装载, 注记即可）。
  --render : 三跑——
             跑0 预热（剥编译, 不画像, 不存 CT）;
             跑1 干净稳态（不画像——基线计时取此跑的 tm; 存 CT, 若给
             --ref-ct 则逐位对 = 跨进程同种子确定性）;
             跑2 画像（扩散/解码分两 profiler 窗口, 存 CT 供与跑1 对 =
             画像不改数值的自检）。
挂钩点（全部猴补丁, 不改生产代码, _ARMED 门控防预热污染）:
  扩散入 = pipe.noise_scheduler.set_timesteps（实例级, 画像跑才 armed）;
  扩散出 = SlidingWindowInferer.__init__（类级——恰在解码段构造前）;
  解码段 = SlidingWindowInferer.__call__（类级, 进出各一次）。
  段界与 pipeline.sample_from_label 内 timings 完全同锚（set_timesteps
  → diffusion_s → inferer 构造 → inferer 调用）。

用法（昇腾容器内, 工作目录=包根）:
  python -X utf8 scripts/op_profile.py --ts --ts-input <your_ct.nii.gz>
  python -X utf8 scripts/op_profile.py --render --label examples/toy_label_512.nii.gz
本地: py_compile 冒烟（torch_npu/totalsegmentator 昇腾环境才有）。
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
_PKG_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _PKG_ROOT)

OUT_DIR = "outputs/profile"
TS_INPUT = "data/ct/case_a_512.nii.gz"  # 通用示例路径; 用 --ts-input 传自己的 CT
LABEL = "examples/toy_label_512.nii.gz"  # 可用 scripts/make_toy_label.py 生成
BUNDLE = "models/maisi/maisi_ct_generative"  # MAISI bundle 目录（--bundle 覆盖）
CKPT = None  # 可选: 微调 ControlNet ckpt; None = base 权重
STEPS = 30
SW = 48
SEED = 0
# 跑1 存 CT 可与 --ref-ct（同口径同种子的历史基线）逐位对——跨进程确定性
REF_CT = None

_ARMED = [False]  # 画像门控: 只在画像跑打开
_HOOKS = {}  # 还原句柄


def _log(msg):
    print("[PROF] " + msg, flush=True)


def _mk_profiler():
    import torch_npu  # noqa: F401  (import 本身完成 NPU 设备注册)
    from torch_npu import profiler as tprof

    acts = [tprof.ProfilerActivity.CPU]
    npu_act = getattr(tprof.ProfilerActivity, "NPU", None)
    if npu_act is not None:
        acts.append(npu_act)
    return tprof.profile(activities=acts)


def _agg_trace(path):
    """chrome trace → (x事件数, 按(cat,op)聚合行, 按cat总耗时)。
    torch_npu 的 trace 顶层是裸事件数组; 标准 chrome 是 {"traceEvents":[…]}。"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict):
        d = d.get("traceEvents", [])
    evs = [e for e in d if isinstance(e, dict) and e.get("ph") == "X"]
    agg, cat_tot = {}, {}
    for e in evs:
        dur = float(e.get("dur") or 0)
        k = (str(e.get("cat", "?")), str(e.get("name", "?")))
        a = agg.setdefault(k, [0, 0.0])
        a[0] += 1
        a[1] += dur
        cat_tot[k[0]] = cat_tot.get(k[0], 0.0) + dur
    rows = [
        {"cat": k[0], "op": k[1], "count": v[0], "dur_total_us": round(v[1], 1)}
        for k, v in agg.items()
    ]
    rows.sort(key=lambda r: -r["dur_total_us"])
    return len(evs), rows, cat_tot


def _dump_prof(prof, tag, wall_s, meta, out_dir):
    """top-N 算子清单: export_chrome_trace（实测唯一可用提取路径,
    CANN 侧同步解析 ~20s 固定开销）+ 进程内聚合; trace 原件留存。"""
    trace_path = os.path.join(out_dir, tag + "_trace.json")
    export_err = parse_err = None
    try:
        prof.export_chrome_trace(trace_path)
    except Exception as exc:
        export_err = repr(exc)
        _log("export_chrome_trace 失败 %r" % exc)
    ev_n, rows, cat_tot = 0, [], {}
    if export_err is None and os.path.exists(trace_path):
        try:
            ev_n, rows, cat_tot = _agg_trace(trace_path)
        except Exception as exc:
            parse_err = repr(exc)
            _log("trace 解析失败 %r" % exc)
    rec = {
        "tag": tag,
        "wall_s": wall_s,
        "meta": meta,
        "trace_path": trace_path,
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
        "export_err": export_err,
        "parse_err": parse_err,
    }
    with open(os.path.join(out_dir, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    lines = [
        "tag=%s wall=%.1fs meta=%s"
        % (tag, wall_s, json.dumps(meta, ensure_ascii=False)),
        "x_events=%d cat_total_s=%s" % (ev_n, json.dumps(rec["cat_total_s"])),
    ]
    lines += [
        "%-16s n=%-7d %10.3fs  %s"
        % (r["cat"][:16], r["count"], r["dur_total_us"] / 1e6, r["op"][:72])
        for r in rows[:35]
    ]
    with open(os.path.join(out_dir, tag + "_table.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    _log(
        "%s wall %.1fs x_events=%d top10(cat,op,count,dur_s): %s"
        % (
            tag,
            wall_s,
            ev_n,
            [
                (r["cat"], r["op"][:40], r["count"], round(r["dur_total_us"] / 1e6, 3))
                for r in rows[:10]
            ],
        )
    )
    return rows


# ---------- 段 1: TS lung_vessels ----------


def cmd_ts(input_path, out_dir, warmup):
    import torch
    import torch_npu  # noqa: F401
    from totalsegmentator.python_api import totalsegmentator

    os.makedirs(out_dir, exist_ok=True)
    dev = "gpu"  # TS 口径; 昇腾容器内经 transfer_to_npu 兼容层映射 NPU
    warm_dir = os.path.join(out_dir, "warm_lvseg")
    prof_dir = os.path.join(out_dir, "ts_lvseg")

    if warmup:
        t0 = time.time()
        totalsegmentator(
            input_path, warm_dir, task="lung_vessels", device=dev, quiet=True
        )
        _log("TS warmup %.1fs（含模型装载+首跑编译，剥噪声用）" % (time.time() - t0))
    try:
        torch.npu.reset_peak_memory_stats()
    except Exception:
        pass
    prof = _mk_profiler()
    t0 = time.time()
    with prof:
        totalsegmentator(
            input_path, prof_dir, task="lung_vessels", device=dev, quiet=True
        )
    wall = time.time() - t0
    try:
        peak = torch.npu.max_memory_allocated() / 1e9
    except Exception:
        peak = float("nan")
    rows = _dump_prof(
        prof,
        "prof_ts_lvseg",
        wall,
        {
            "input": input_path,
            "task": "lung_vessels",
            "device": dev,
            "note": "python_api 逐调用装载会计入画像窗",
            "peak_gb": peak,
        },
        out_dir,
    )
    _log("ts_done op_rows=%d peak %.1fGB" % (len(rows), peak))


# ---------- 段 2: 渲染三跑（0 预热 / 1 干净稳态 / 2 画像） ----------


def _install_hooks(pipe, prof_diff, prof_dec):
    import monai.inferers as mi

    cls = mi.SlidingWindowInferer

    sch = pipe.noise_scheduler
    _orig_sts = sch.set_timesteps

    def _sts(*a, **kw):
        r = _orig_sts(*a, **kw)
        if _ARMED[0]:
            prof_diff.__enter__()
            _log("prof_diff entered（set_timesteps 后=扩散段起点）")
        return r

    sch.set_timesteps = _sts

    _orig_init = cls.__init__

    def _init(self, *a, **kw):
        if _ARMED[0]:
            try:
                prof_diff.__exit__(None, None, None)
                _log("prof_diff exited（inferer 构造前=扩散段终点）")
            except Exception as exc:
                _log("prof_diff exit 异常 %r（忽略）" % exc)
        return _orig_init(self, *a, **kw)

    _orig_call = cls.__call__

    def _call(self, *a, **kw):
        if not _ARMED[0]:
            return _orig_call(self, *a, **kw)
        prof_dec.__enter__()
        try:
            _log("prof_dec entered（滑窗解码段）")
            return _orig_call(self, *a, **kw)
        finally:
            prof_dec.__exit__(None, None, None)
            _log("prof_dec exited")

    cls.__init__ = _init
    cls.__call__ = _call
    _HOOKS["cls"] = (cls, _orig_init, _orig_call)

    def _restore():
        sch.set_timesteps = _orig_sts
        cls.__init__, cls.__call__ = _orig_init, _orig_call

    return _restore


def cmd_render(label_path, out_dir, warmup, bundle=BUNDLE, ckpt=CKPT, ref_ct=REF_CT):
    import SimpleITK as sitk
    import torch
    import src.generation.pipeline as pl  # noqa: F401
    from src.generation.pipeline import MaisiPipeline

    os.makedirs(out_dir, exist_ok=True)
    pipe = MaisiPipeline.from_bundle(
        bundle,
        output_size=(512, 512, 512),
        spacing=(1.0, 1.0, 1.0),
        num_inference_steps=STEPS,
        controlnet_ckpt=ckpt if ckpt and os.path.exists(ckpt) else None,
        sw_size=(SW, SW, SW),
    )
    label_img = sitk.ReadImage(label_path)

    results = {
        "runs": [],
        "label": label_path,
        "bundle": bundle,
        "steps": STEPS,
        "sw": SW,
        "seed": SEED,
        "ckpt": "ft" if ckpt and os.path.exists(ckpt) else "base",
    }
    restore = None
    prof_diff = prof_dec = None
    try:
        prof_diff = _mk_profiler()
        prof_dec = _mk_profiler()
        restore = _install_hooks(pipe, prof_diff, prof_dec)

        for run in range(3):
            if run == 0 and not warmup:
                continue
            what = (
                "跑0 预热(剥编译)"
                if run == 0
                else "跑1 干净稳态(基线计时)"
                if run == 1
                else "跑2 画像"
            )
            if run == 2:
                _ARMED[0] = True
                try:
                    torch.npu.reset_peak_memory_stats()
                except Exception:
                    pass
            t0 = time.time()
            try:
                ct, _, tm = pipe.sample_from_label(
                    label_img, seed=SEED, return_time=True
                )
            except Exception:
                if run == 2:  # 异常时强退 profiler 防悬挂
                    for p in (prof_diff, prof_dec):
                        try:
                            p.__exit__(None, None, None)
                        except Exception:
                            pass
                raise
            wall = time.time() - t0
            run_rec = {
                "run": run,
                "what": what,
                "diffusion_s": round(tm.get("diffusion_s", float("nan")), 2),
                "decode_s": round(tm.get("decode_s", float("nan")), 2),
                "wall_s": round(wall, 1),
                "profiled": run == 2,
            }
            if run == 1:
                # 干净稳态 CT: 跨进程确定性对照（--ref-ct 同口径同种子）
                img = sitk.GetImageFromArray(ct.astype(np.float32))
                img.CopyInformation(label_img)
                p1 = os.path.join(out_dir, "render_run1_clean.nii.gz")
                sitk.WriteImage(img, p1)
                run_rec["ct_saved"] = p1
            if run == 2:
                img = sitk.GetImageFromArray(ct.astype(np.float32))
                img.CopyInformation(label_img)
                p2 = os.path.join(out_dir, "render_run2_profiled.nii.gz")
                sitk.WriteImage(img, p2)
                run_rec["ct_saved"] = p2
                try:
                    run_rec["peak_gb"] = round(
                        torch.npu.max_memory_allocated() / 1e9, 2
                    )
                except Exception:
                    run_rec["peak_gb"] = None
            results["runs"].append(run_rec)
            _log(
                "%s: diffusion %.1fs decode %.1fs wall %.1fs %s"
                % (
                    what,
                    tm.get("diffusion_s", float("nan")),
                    tm.get("decode_s", float("nan")),
                    wall,
                    json.dumps(
                        {
                            k: v
                            for k, v in run_rec.items()
                            if k in ("peak_gb", "ct_saved")
                        }
                    ),
                )
            )
            if run == 2:
                _ARMED[0] = False
    finally:
        if restore is not None:
            restore()
        _ARMED[0] = False

    # 画像窗 wall（用 tm 的段锚对齐, 不依赖挂钩内部计时）
    r2 = next((r for r in results["runs"] if r.get("run") == 2), {})
    r1 = next((r for r in results["runs"] if r.get("run") == 1), {})
    try:
        _dump_prof(
            prof_diff,
            "prof_render_diffusion",
            r2.get("diffusion_s", float("nan")),
            {
                "run": 2,
                "note": "扩散段=30 步 UNet+ControlNet+scheduler",
                "clean_run1_diffusion_s": r1.get("diffusion_s"),
            },
            out_dir,
        )
        _dump_prof(
            prof_dec,
            "prof_render_decode",
            r2.get("decode_s", float("nan")),
            {
                "run": 2,
                "note": "解码段=64 窗滑窗 VAE 解码",
                "clean_run1_decode_s": r1.get("decode_s"),
            },
            out_dir,
        )
    except Exception as exc:
        _log("dump 异常 %r" % exc)

    # 跑1 vs 跑2 逐位对（画像不改数值）+ 跑1 vs ref-ct（跨进程同种子确定性）
    checks = {}
    try:
        import SimpleITK as sitk2

        p1 = os.path.join(out_dir, "render_run1_clean.nii.gz")
        p2 = os.path.join(out_dir, "render_run2_profiled.nii.gz")
        a1 = sitk2.GetArrayFromImage(sitk2.ReadImage(p1))
        a2 = sitk2.GetArrayFromImage(sitk2.ReadImage(p2))
        checks["run1_vs_run2_bitident"] = bool((a1 == a2).all())
        if ref_ct and os.path.exists(ref_ct):
            b = sitk2.GetArrayFromImage(sitk2.ReadImage(ref_ct))
            if b.shape == a1.shape:
                checks["run1_vs_ref_bitident"] = bool((a1 == b).all())
                checks["run1_vs_ref_mae_hu"] = float(np.abs(a1 - b).mean())
    except Exception as exc:
        checks["error"] = repr(exc)
    results["integrity"] = checks

    with open(
        os.path.join(out_dir, "prof_render_summary.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    _log(
        "render_summary_saved %s integrity=%s"
        % (
            os.path.join(out_dir, "prof_render_summary.json"),
            json.dumps(checks, ensure_ascii=False),
        )
    )


def main():
    ap = argparse.ArgumentParser(
        description="算子级 profiling: TS lung_vessels + 渲染扩散/解码分段"
    )
    ap.add_argument("--ts", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--ts-input", default=TS_INPUT, help="[ts] 输入 CT")
    ap.add_argument("--label", default=LABEL, help="[render] 条件标签")
    ap.add_argument(
        "--bundle", default=BUNDLE, help="[render] MAISI bundle 目录（与其余脚本一致）"
    )
    ap.add_argument(
        "--ref-ct", default=REF_CT, help="[render] 可选历史基线 CT (跨进程逐位同检查)"
    )
    ap.add_argument(
        "--ckpt",
        default=CKPT,
        help="可选: 微调 ControlNet ckpt; 缺省走 bundle base 权重",
    )
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()
    warmup = not args.no_warmup
    if args.ts:
        cmd_ts(args.ts_input, args.out_dir, warmup)
    elif args.render:
        cmd_render(
            args.label,
            args.out_dir,
            warmup,
            bundle=args.bundle,
            ckpt=args.ckpt,
            ref_ct=args.ref_ct,
        )
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
