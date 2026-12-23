# Known issues / 已知问题（910C 实测踩坑清单）

> 全部为 2026-12-02~03 在 Ascend 910C（CANN 9.2.1 / torch 2.10.0 / torch_npu 2.10.0.post7 /
> monai 1.6.2）实测收口的条目。研究/工程基线，非临床用途。

## 1. 512³ 解码 OOM（sw80 单 die 不可行，sw48 是主路）

- 解码滑窗第 1/8 窗需 **31.25 GiB 连续块**（`MaisiGroupNorm3D` 三份同形拷贝 + affine `mul_`
  广播在 NPU 物化 4×：31.25 = 7.81×4 整），叠扩散残留 28.60 GiB + 驱动保留 ~3 GiB > 单 die 61.27 GiB。
- **不是** one-hot（条件是 8ch 位平面，512³ 仅 2.1 GB）。
- ALLOC_CONF 救不了整块连续需求。**解法：`sw_size=48`**（潜空间窗），峰值 18.2 GB，PASS。
- 代价：窗数 8→64，解码 ~+400%（小窗吃不满 AICore）——由 GroupNorm 补丁（`scripts/gn_patch.py`）收回（decode −63%）。
- **窗批并行（`MAISI_SW_BATCH=4`）是负收益**：decode 71.6→401.2 s（慢 5.6×）、峰值 18.2→56.3 GB
  （4 窗激活同驻留→分配器慢路径）。默认维持 1。

## 2. MONAI 1.6.2 两个 NPU 兼容缺陷（详见 MONAI_UPSTREAM_NOTES.md）

- **`_cat_inputs` 只特判 cuda**：空间 ≥500 的 CPU 拼接路径，NPU 张量不落 CPU → 混设备 cat 崩。
  512³ 整块 encode 必触发。设备无关写法见 MONAI_UPSTREAM_NOTES.md（缺陷①附已验证代码）；
  本仓渲染链（滑窗解码，窗 ≤320）不触发。
- **`MaisiGroupNorm3D` 逐组 fp32 物化 + save_mem 逐块整池释放**：解码段 29.1 万次 Free /
  36.1 s（墙钟一半）+ var/VarCorrection 碎核链 ~15–18 s。GroupNorm 补丁（F.group_norm 融合 +
  全模块关 save_mem）decode −63%，MAE 0.057 HU，数值安全。

## 3. 环境/容器坑

| 坑 | 现象 | 解法 |
|---|---|---|
| ALLOC_CONF 互斥 | torch_npu 2.10 上 `expandable_segments:True` 与 max_split_size/gc_threshold 同设**硬错误** | 去掉 expandable_segments（env.sh 已注） |
| /dev/shm 64M | nnUNet pin_memory 崩 | 容器 `--shm-size=16g` |
| 设备节点不全 | device_count=0 | 挂载需含 `devmm_svm`、`hisi_hdc`（不止 davinci*+manager） |
| weights_only=True | 自产 ckpt 带 `torch_npu.npu._format.Format` 对象被拒载 | 自产可信 ckpt 用 `weights_only=False` |
| 容器时钟 UTC | 产物时间戳与宿主差 8h | 读档注意换算 |
| pip 依赖树顶 torch | timm→torchvision 未钉版会解析到新版 torch 拆配对 | pip 不碰 torch/torch_npu；torchvision 钉同代 + --no-deps |

## 4. 表征/条件边界（模型侧，不是平台 bug）

- **VAE 固定 4×**：512³@1.0 潜体素 4 mm；VAE 往返气道分支恢复率 384³ 档仅 46.2%/34.3%（<50%），
  256³ 档 27.1%/18.5%——**2–3 mm 细分支是亚潜体素，表征上限实证**。肺容积/壁厚基本保真，
  塌的只有分支拓扑。
- **ControlNet 条件编码器也是 4×**（两次 stride-2）：细气道条件进网络前被平均。
  但条件**有效**（去气道分支数 −54%/−88%；换树树级跟随 Dice 0.37/0.31；×0.5 剂量整图崩塌）——
  "模型忽略条件"假设证伪；瓶颈在表征不在条件通路。
- **生成侧 384³ ≥ 512³**（气道分支 31vs17、18vs13）：模型实验用 384 省算力，512 留壁厚精度档。
  256³@1.5 生成质量不足（细气道条件保真度不足，base 模型渲出软组织袖套）。
- 更细结构需级联 0.5 mm patch / 树先生成等架构路线，不是提网格能解决。

> 注：本节条件消融（去气道/换树/剂量）与生成侧分辨率阶梯数字来自
> [`BENCHMARK.md §6`](BENCHMARK.md) 标注 ft 的内部微调权重（不随仓分发，见
> [`WEIGHTS.md §3`](WEIGHTS.md)）；VAE 往返恢复率为公开 base 权重口径。

## 5. 性能定性（算子级画像背书，`scripts/op_profile.py`）

- **瓶颈不在数学核**：TS 真 Conv3D 仅 1.65 s（2%），Free 占 38%；扩散数学核 ~15 s，
  缺口在 dtype 转换链（~20.7 s）+ EVENT WAIT（15.4 s）+ 分配释放；
  解码 Free 占一半（GroupNorm 补丁已收）。
- **attention 全融合无回退**（`scripts/attn_probe.py` 三证据：计时比 0.22 / 峰值物证 70.5/94.9 MB vs 理论 L×L
  536.9 MB/17.2 GB / 三后端枚举一致）——"3D latent 必掉 math"假设证伪，无需分块。
- **TS 无算子级 CPU 回退**（禁回退跑通、清单空）；TASK_QUEUE 1→2 / 绑核零收益（容器默认已 1）。

## 6. 测量口径警示

- **共享环境干扰只打扩散段计时**（可至 10×），不打解码段——扩散计时取多次采样，decode 是稳定维。
- **NPU/GPU、甚至不同 torch 版本的 CPU RNG 都不同源**：跨平台逐位对齐须显式注入 latents；
  同平台 A/B 用同种子即可。
- **TS 评价必须用原生网格 CT**：HU 裁 ±1000 的对照件人体检测判空。
- 支数/代数绝对值**仅同内核可比**（TS 版本/平台不同读数不同）；跨平台比须同机重基线。
