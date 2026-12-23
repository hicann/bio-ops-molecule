# Benchmark：MAISI 3D CT 生成 on Ascend 910C（实测）

> 测量日期 2026-12-02 ~ 2026-12-03。所有数字为**单机实测**，口径（硬件/软件/网格/种子/步数）
> 逐项标注。输入为两例去标识化胸部 CT（Case A / Case B，**数据本体不随仓分发**）；
> 冒烟复现请用 `scripts/make_toy_label.py` 合成标签或 LIDC-IDRI 公开数据（见 `WEIGHTS.md`/README）。
> 计时与聚合指标不含患者信息。**性能类数字（时延/显存/算子计数）均以公开 base 权重测得**；
> §6 已知边界中标注 ft 的观察使用内部微调 ckpt（不随仓分发），方向性结论与具体权重无关。

---

## 1. 环境

| 项 | 值 |
|---|---|
| 硬件 | Ascend 910C（A3），8 NPU × 2 die；**每 die 61.2 GiB HBM**（torch 设备级=单芯） |
| 主机 | openEuler 22.03 SP4，aarch64，鲲鹏 640 核，1 TB RAM |
| 运行形态 | 容器（`--shm-size=16g`；设备节点需含 devmm_svm/hisi_hdc） |
| CANN | **9.2.1**（本适配实测环境；其他 CANN/torch_npu 配对未验证） |
| torch / torch_npu | **2.10.0+cpu / 2.10.0.post7**（镜像配对，pip 不碰） |
| Python | 3.12.16 |
| MONAI | 1.6.2（MAISI bundle v1.0.2，权重 autoencoder 84M / diffusion_unet 2.17G / controlnet 288M） |
| TotalSegmentator | 2.18.0（nnunetv2 2.8.1，Dataset117/297 权重） |

**计时警示（多负载共机实测）**：测试机为共享环境，其他负载突发时只影响**扩散段**计时
（小算子密集下发、对同步敏感，单次波动可达 10×），不影响解码段（滑窗重计算不受扰）。
**扩散段计时须多次采样判读；解码段耗时是稳定计时维。**

## 2. 渲染基线（512³@1.0，sw48，steps30，seed0，单 die）

| 配置 | diffusion | decode | total | peakAlloc | peakRsvd | 判定 |
|---|---|---|---|---|---|---|
| sw80（bundle 默认窗） | — | — | — | — | — | **OOM**：解码第 1/8 窗需 31.25 GiB 连续块 + 扩散残留 28.60 GiB + 驱动保留 ~3 GiB > 61.27 GiB |
| **sw48 原路（补丁关，MAISI_GN_OPT=0）** | 46.9 s（首跑含编译）/ 40.75 s（稳态） | **69.3–71.6 s** | ~127 s | **18.2 GB** | 65.3 GB（≈die 99%） | PASS，512³@1.0 单 die 可运行 |
| sw48 + sw_batch=4（`MAISI_SW_BATCH=4`） | 45.8 s | **401.2 s（慢 5.6×）** | — | 56.3 GB | 65.3 GB | **负结果**：窗批并行反收益（4 窗激活同驻留→分配器慢路径），默认维持 1 |
| sw48 + steps20（步数压缩） | 39.7 s | 71.0 s | 119.5 s（−6%） | 18.2 GB | — | 质量中性（评价指标逐维 ±0.7% 内），可作吞吐档 |

- 256³@1.5 对照：23 s/例（含模型加载）；吞吐无瓶颈，但**生成质量不足**（见 §6）。
- sw48 解码窗数 8→64，单窗 ~1.10 s 小体量吃不满 AICore——“开销 +20-50%”预期实测 ~+400%，
  是避开 OOM 的代价，也是第 3 节优化的靶点。

## 3. GroupNorm 融合补丁（本包核心贡献）

四组对照（同进程同种子，512³@1.0 sw48 steps30 seed0；猴补丁全可逆，不改 monai 源码）：

| 组 | 改动 | decode_s | vs 原路 | 数值 |
|---|---|---|---|---|
| A `orig` | 原路基线 | **69.3** | — | 锚（与独立进程渲染逐位同） |
| B `orig_noec` | 仅关 save_mem（empty_cache） | **37.1** | **−46%** | 与 A **逐位同**（释放不改数值） |
| C `native16` | F.group_norm 融合 + 仿射权重一次性 fp16 | **53.5** | −23% | MAE 0.057 HU |
| **D `native16_noec`** | **C + 全模块关 save_mem（默认启用）** | **25.6** | **−63%** | 与 C 逐位同 |

**判据全过**（冻结口径：decode ≤55 s 放行；MAE ≤2 HU）：

- 数值：A→D 全体素 **MAE 0.057 HU**（门限 35 倍余量）；max 36 HU 为孤立体素；
  >10 HU 占 0.0076%、>50 HU 占 0%。
- 峰值显存 **18.19 GB 不变**（收益在时间不在显存）。
- 端到端 wall 118→76.3 s（**−35%**）。
- **画像塌缩（改到点上的证据）**：`aten::var` 53,248→**0**；VarCorrection 链 26,624→**0**；
  `empty_tensor` 16.6 万→1.08 万（−93%）；`Free` 29.1 万→2.35 万（−92%）；
  x_events 226.7 万→15.2 万。Conv3D 9.26 s / Upsample 4.85 s / TransData 2.27 s **分毫不动**
  （数学核零扰动）。
  口径注：var/VarCorrection/empty_tensor 塌缩在 C 组融合画像即可见（`gn_ab` 内建解码画像
  挂 C 组，save_mem 仍开）；**Free −92% 需关释放（D 组）**——复现走 `op_profile.py
  --render` 默认运行（渲染默认开补丁即 D 形态），`gn_ab` 画像里 Free 不塌缩属预期。

**多种子复验（seeds 1/2/3，原路/补丁成对同进程）**：逐对 MAE **0.058 / 0.055 / 0.056 HU**
（带 ±0.002）；decode 原路 70.1/70.6/71.0 s vs 补丁 **25.6/25.7/25.7 s**（2.7× 稳定复现）。

**机制**（monai 1.6.2 源码核对 + 第 4 节算子画像互证）：
1. `MaisiGroupNorm3D.forward` 逐组 fp32 物化 + ~10 碎核统计链（var/mean/sub/div/sqrt/expand/cast）；
   NPU 上 `F.group_norm` 走融合核（扩散段 aclnnGroupNorm 侧证：2970 次仅 1.2 s）——融合核现成，
   只差把解码侧接上。
2. `save_mem=True`（默认）在 GN/ResBlock/stage 容器**三处**逐块调 `_empty_cuda_cache`，
   经 transfer shim 映射为 NPU 整池释放——算子画像 29 万次 Free / 36.1 s 的主源。
   故关释放必须全模块扫，不能只扫 GN 实例。

复现：`python scripts/gn_ab.py --selftest`（CPU 数值/还原三验）→ `--ab --label <512标签>`。
补丁：`scripts/gn_patch.py`（arm/disarm 可逆）；渲染管线默认启用（`MAISI_GN_OPT=1`）。

## 4. 算子级画像（torch_npu 2.10 方法注记）

**方法坑（已修，脚本内兼容）**：torch_npu 2.10 的 profile **无 key_averages/table**（与 torch 非同构）；
提取改 `export_chrome_trace` + 进程内聚合；chrome trace 顶层是**裸事件数组**（非 `{"traceEvents":[…]}`），
解析需兼容两形态；export 带 CANN 侧 ~20 s 固定解析开销。画像不改数值（run1=run2 逐位同）。
原路画像（本节表格口径）须 `MAISI_GN_OPT=0` 运行 `scripts/op_profile.py --render`——渲染默认开补丁。

| 段 | 墙钟 | 真数学核 | 浪费大头 |
|---|---|---|---|
| TS lung_vessels 单例 | 77.8 s（含 python_api 装载 ~15 s） | Conv3D 核仅 **1.65 s（2%）** | **Free 29.7 s = 38%**（44.6k 次）+ 装载 + 同步点（item/is_nonzero 单次 ~300 ms） |
| 扩散 30 步（稳态） | 40.75 s | ~15 s（Conv3DV2 7.2 s + FlashAttentionScore 5.9 s + GroupNormSilu 1.2 s） | **dtype 转换链 ~20.7 s**（to/_to_copy/copy_ 7.8k 次）+ EVENT WAIT 15.4 s + 分配/释放 ~30 s |
| 解码 64 窗（原路） | 69.5 s | Conv3DV2 9.2 s + Upsample 4.8 s + TransData 2.3 s | **Free 36.1 s = 墙钟一半**（29.1 万次）+ GN 碎核链 ~15–18 s + empty_tensor 16.6 万次 |

**结论：910C 上该负载的瓶颈不在数学核，在显存释放、dtype 转换、调度/同步。**
扩散段数学核 ~15 s、总墙钟 40.75 s——缺口在转换链、同步与分配释放，是结构性的，不在算力。
后续攻击面：fp16 全程化（削转换链）、流水化（压同步）；TS 侧=释放/装载/调度。

## 5. 平台行为实测（TS / attention / 下发）

| 项 | 实测 | 对照/判定 |
|---|---|---|
| TS 单例 | total **19.72 s**（--fast 形态）/ lung_vessels **90 s**（wall，含首跑编译） | 稳态 77.8 s（§4）；瓶颈在释放/装载/调度 |
| TS 禁回退 | `TORCH_NPU_FALLBACK_CPU_DISABLE=1` 全程跑通 **99 s**，**回退算子清单为空** | TS 在 910C **无算子级 CPU 回退**；慢因不在缺算子 |
| 下发旋钮 | TASK_QUEUE_ENABLE 1→2、numactl 绑核：TS 三组 103/103/101 s（±2% 内） | **零收益**；容器镜像默认已烘 =1；微基准纯下发负载 mode0 18 µs/op vs mode1/2 10–11 µs/op（旋钮活，但 TS 不缺下发） |
| attention 分支探针（`scripts/attn_probe.py`） | 渲染期 SDPA 48 次调用仅两形状 `[1,16,4096,32]`×27 + `[1,8,32768,32]`×21（fp16）；计时比 0.22（快手写 math 4.5×）；峰值物证 70.5/94.9 MB vs 理论 L×L 536.9 MB/17.2 GB | **全融合，无 math 回退**——"3D latent 超 N≤2048 限制必掉 math"假设**证伪**；attention 占扩散步 ~16%，非瓶颈 |
| 随机数 | 噪声 CPU 生成已就位（就地同种子确定）；但 torch 2.5.1 vs 2.10 的 CPU RNG **跨版本不同源** | 跨平台逐位对齐须显式注入 latents；同平台 A/B 不受影响 |

## 6. 已知边界（模型侧，与运行硬件无关）

> 实测观察：VAE 往返类以公开 base 权重测得；条件消融/分辨率类（标 ft）以内部微调
> ControlNet 测得（不随仓分发），方向性结论可用 base 权重跑同口径消融验证。

**VAE 往返（无扩散无 ControlNet，encode→decode，base 权重）**：

| 网格 | 气道分支恢复率 rt/ref（Case A / Case B） | 判定 |
|---|---|---|
| 256³@1.5 | 27.1% / 18.5% | 随潜体素单调劣化 |
| **384³@1.0（最大完整档）** | **46.2% / 34.3%** | **双双 <50% → 表征上限实证**（4 mm 潜体素装不下 2–3 mm 细分支） |
| 512³@1.0 | 整块编码不可行（MONAI 缺陷①，见上游注记） | — |

保真项：肺容积/叶段比 ~0.95–1.05、壁厚类指标比值 0.73–1.23 基本保留；
**塌的只有分支拓扑**（气道树长 0.28–0.46、气道代数 0.46–0.85、壁体积 0.62–0.72）。
管 phantom（1/2/3/4/6/8/12 mm FWHM）对照与潜体素预测一致。

**条件消融（512³，渲染直出，ft）**：

| 变体 | 结果 | 判定 |
|---|---|---|
| 去气道（EDT 填充，非置 0） | 气道分支 **−53.8% / −88.2%**；TS 气道体素 −95%；原气道区 HU −612/−695 → −30/−158（空气→软组织） | **条件有效**（"模型忽略细条件"假设证伪）；气道外 MAE 仅 11.9/16.4 HU（消融局部性极好） |
| 换树（对侧例气道平移植入） | TS 气道 Dice 供体 **0.37/0.31** vs 受体 0.15/0.18 | **树级跟随成立**——条件在树级有效、细尺度失效=表征上限（与 VAE 往返互证） |
| 条件降 4 mm | 体素实现率 53%→49% 几乎不降；分支 17→13 / 13→2 降 | 高分辨率条件喂的是分支细节 |
| 条件位平面 ×0.5 | **整图崩塌**（TS 气道 0 体素、全身均值 HU −134/−79→+183/+219，均质致密无肺） | 条件通路是渲染的全部骨架，剂量响应极陡且全局 |

**分辨率阶梯（生成侧，ft）**：384³@1.0 **≥** 512³@1.0 两例全指标一致
（气道分支 31 vs 17、18 vs 13；树体素实现率 68/64% vs 53/56%；代数 7 vs 4/5）。
**同一模型下 384³@1.0 是性价比档，512 保留给壁厚精度需求。**
256³@1.5 生成质量不足（64³ 潜空间对细气道条件保真度不足；base 模型把气道树类渲成软组织袖套）。

## 7. 环境与复现注意事项（详见 KNOWN_ISSUES.md）

1. **ALLOC_CONF 互斥**：torch_npu 2.10 上 `expandable_segments:True` 与另两项同设**硬错误**——去掉。
2. **/dev/shm 64M**：nnUNet pin_memory 崩——容器 `--shm-size=16g`。
3. **weights_only=True 拒载自产 ckpt**：NPU 机存出的 ckpt 带 `torch_npu.npu._format.Format` 对象——
   自产可信 ckpt 用 `weights_only=False`。
4. **MONAI 1.6.2 两个 NPU 兼容缺陷**（设备无关写法与修复建议见 MONAI_UPSTREAM_NOTES.md）：
   - `_cat_inputs` 空间 ≥500 的 CPU 拼接路径只特判 cuda，NPU 张量不落 CPU → 混设备 cat 崩；
   - `MaisiGroupNorm3D` 逐组物化 + save_mem 逐块整池释放（第 3 节补丁靶点）。
5. **设备节点**：容器缺 `devmm_svm`/`hisi_hdc` 时 device_count=0。
6. **TS 输入值域**：HU 裁 ±1000 的对照件 TS 人体检测判空——TS 评价必须用原生网格 CT。
7. **容器时钟 UTC**：与宿主差 8 h，读产物时间戳注意。

## 8. 复现口径

- 性能类数字（时延/显存/算子计数/渲染/GroupNorm 对照）：**公开 base 权重即可复现**（与 ckpt 无关）。
- §6 已知边界中标注 ft 的观察（条件消融、分辨率阶梯）使用内部微调 ckpt（**不随仓分发**）；
  复现者可用 base 权重跑同口径消融，验证同方向现象。
- 输入 CT 不随仓分发；冒烟用 toy 标签，定量复现建议 LIDC-IDRI（TCIA 条款，见 WEIGHTS.md）。
- 共享环境计时：每环节 npu-smi 前后对照；扩散段取多次采样。
