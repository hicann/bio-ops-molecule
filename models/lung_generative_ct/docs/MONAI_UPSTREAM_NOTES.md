# MONAI 上游反哺注记（两个 NPU 兼容缺陷 + 一个性能建议）

> 基于 monai **1.6.2**（`monai/apps/generation/maisi/networks/autoencoderkl_maisi.py`）源码核对
> + Ascend 910C（CANN 9.2.1 / torch_npu 2.10.0.post7）实测。本包对缺陷②③以**可逆猴补丁**绕过
> （`scripts/gn_patch.py`），缺陷①给出修复建议；均不改 monai 源码。欢迎转提 MONAI issue/PR。

## 缺陷① `_cat_inputs`：CPU 拼接路径只特判 cuda（NPU 必崩）

**位置**：`MaisiGroupNorm3D._cat_inputs`（空间尺寸 ≥500 时走"CPU 拼接省显存"路径）。

**现象**：512³ 整块前向（如 VAE encode）必触发——NPU 张量不被搬到 CPU，
`torch.cat` 混设备直接崩（NPU 侧报错签名 `wrapper_NPU__cat`）。

**根因**：该路径的设备判断硬编码 `cuda`（源码判 `input_type = inputs[0].device.type`，
仅 `input_type == "cuda"` 时首块才 `.to("cpu")`、返回值才回搬）；NPU 张量
`device.type` 为 `"npu"`，首块留在 NPU——与循环内已落 CPU 的块混设备 `cat`。

**修复建议（设备无关化）**：按 `x.device.type != "cpu"` 判断并 `.to("cpu")`，
拼接后回搬原设备。已在 910C 上验证的等价写法（与原 cuda 分支语义逐行一致，
仅扩到任意非 cpu 设备类型）：

```python
def _cat_inputs_device_aware(self, inputs):
    dev_type = inputs[0].device.type
    input = inputs[0].clone()
    if dev_type != "cpu":
        input = input.to("cpu", non_blocking=True)
    inputs[0] = 0
    for k in range(len(inputs) - 1):
        input = torch.cat((input, inputs[k + 1].cpu()), dim=1)
        inputs[k + 1] = 0
    if dev_type != "cpu":
        input = input.to(dev_type, non_blocking=True)
    return input

MaisiGroupNorm3D._cat_inputs = _cat_inputs_device_aware
```

**影响面**：任何在非 CUDA 加速设备（NPU/XPU 等）上跑 ≥500 空间尺寸 MAISI 前向的用户。
本仓渲染链（滑窗解码，窗 ≤320）不触发；仅整块前向（如 512³ VAE encode）需要。

## 缺陷②（性能）`MaisiGroupNorm3D.forward`：逐组 fp32 物化 + 碎核统计链

**现象（910C 解码段画像，512³ sw48 64 窗）**：
- 逐组 `view(n,g,C/g,D,H,W)` 后 `input[:,i:i+1].to(float32)` 每组一趟物化；
- 统计拆成 ~10 个碎核（var/mean/sub/div/sqrt/expand/cast），`aten::var` 53,248 次、
  VarCorrection 链各 26,624 次、Cast ~5.5 万次，合计 ~15–18 s；
- `empty_tensor` 16.6 万次分配。

**对照**：同网络扩散段的标准 `nn.GroupNorm` 走 NPU 融合核
（aclnnGroupNorm/GroupNormSilu，2970 次仅 1.2 s）——**融合核现成，解码侧没接上**。

**修复建议**：语义核对后（本包已核：标准 GroupNorm 语义，biased var、eps 同位、in-place 仿射，
与 `F.group_norm` 逐式等价），forward 直接走 `F.group_norm`（统计在融合核内高精度完成），
仿射 `mul_/add_` in-place；fp16 环境下仿射权重可一次性降精度免逐调用转换。

**实测收益（本包 GroupNorm 补丁四组对比，详见 [`BENCHMARK.md §3`](BENCHMARK.md)）**：
decode 69.3→53.5 s（−23%，仅融合）；合账（+缺陷③）25.6 s（**−63%**）；
MAE 0.057 HU、>50 HU 体素 0%；画像 var/VarCorrection 清零、empty_tensor −93%。

## 缺陷③（性能）`save_mem=True` 默认逐块整池释放

**位置**：`_empty_cuda_cache` 触发点**不止 GN 内部**——MaisiResBlock、stage 容器逐块也调
（源码 L490/493/699/887 一带）。

**现象**：`save_mem` 默认 True，每次 GN/每块后 `torch.cuda.empty_cache()`（经 shim 映射 NPU
整池释放）——解码段 **29.1 万次 Free / 36.1 s = 墙钟一半**；TS 侧同样 44.6k 次 / 29.7 s = 38%。

**修复建议**：`save_mem` 改 opt-in（默认 False），或仅在真实 OOM 压力时触发；
至少提供全局开关。关闭后数值**逐位不变**（释放不改数值，本包 B 与 A 逐位同实证），
单独收益 **−46%** decode。

**注意**：关闭必须扫 `model.modules()` 全体带 `save_mem` 属性的模块（GN/ResBlock/stage 三处），
只关 GN 实例会漏。

## 复现与证据

- 补丁源：`scripts/gn_patch.py`（arm/disarm 全可逆 + CPU 自检三验）；
- A/B harness：`scripts/gn_ab.py --selftest | --ab`；
- 画像方法：`scripts/op_profile.py`（torch_npu 2.10 无 key_averages，chrome trace 聚合，
  顶层裸事件数组兼容）；
- 数字与口径：[`BENCHMARK.md §3/§4`](BENCHMARK.md)。
