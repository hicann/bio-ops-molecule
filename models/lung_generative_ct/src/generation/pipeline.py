# -*- coding: utf-8 -*-
"""MAISI 渲染流程封装 (直接调用 bundle 组件, 绕过候选 mask 库)。

输入一张标签图 (132 类单值, RAS 定向、带 spacing/origin), 由 MAISI 的
ControlNet 组件引导潜扩散、再经自编码器解码为 CT。本类只做推理, 不触发
mask 生成阶段。bundle 的脚本目录 (rectified_flow.py 等) 按需加入 sys.path。

典型用法:
  pipe = MaisiPipeline.from_bundle("models/maisi/maisi_ct_generative",
                                   output_size=(256,256,256), spacing=(1.5,1.5,1.5))
  ct, label = pipe.sample_from_label("label132.nii.gz", seed=0)
"""

import os
import sys
import time

import numpy as np
import torch
from monai.bundle import ConfigParser
from monai.inferers import SlidingWindowInferer
from tqdm import tqdm


class _ReconModel(torch.nn.Module):
    """scale 还原后走自编码器第二阶段解码 (与 bundle sample.py 一致)。"""

    def __init__(self, autoencoder, scale_factor):
        super().__init__()
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor

    def forward(self, z):
        return self.autoencoder.decode_stage_2_outputs(z / self.scale_factor)


def binarize_labels(x, bits=8):
    """标签张量 → 8 位位平面 (B,8,H,W,D)。与 bundle utils.binarize_labels 同口径。"""
    mask = 2 ** torch.arange(bits, device=x.device, dtype=x.dtype)
    return (
        x.unsqueeze(-1).bitwise_and(mask).ne(0).byte().squeeze(1).permute(0, 4, 1, 2, 3)
    )


def _ras_remap(direction_lps):
    """sitk direction (LPS 世界) → (perm, flip): 数组 (x,y,z) 到 (R,A,S) 的重排/翻转。

    与 bundle read_mask_information 的 Orientationd(axcodes="RAS") 同口径;
    立方体下轴序错了不报错、只把解剖转置, 须显式重排。
    """
    aff = np.diag([-1.0, -1.0, 1.0]) @ np.asarray(direction_lps, dtype=float).reshape(
        3, 3
    )
    perm, flip = [], []
    for t in range(3):
        j = int(np.argmax(np.abs(aff[t])))
        perm.append(j)
        flip.append(bool(aff[t, j] < 0))
    return perm, flip


def to_ras_array(arr_zyx, direction_lps):
    """ZYX 数组 + sitk direction → (R,A,S) 数组 (模型条件轴序)。"""
    perm, flip = _ras_remap(direction_lps)
    a = np.transpose(np.asarray(arr_zyx), (2, 1, 0))
    a = np.transpose(a, perm)
    for t in range(3):
        if flip[t]:
            a = np.flip(a, axis=t)
    return a


def from_ras_array(arr_ras, direction_lps):
    """(R,A,S) 数组 → ZYX 存储序 (to_ras_array 的逆)。"""
    perm, flip = _ras_remap(direction_lps)
    a = np.asarray(arr_ras)
    for t in range(3):
        if flip[t]:
            a = np.flip(a, axis=t)
    a = np.transpose(a, np.argsort(perm))
    return np.transpose(a, (2, 1, 0))


def load_bundle_components(bundle_root, output_size, spacing):
    """解析 bundle inference.json → 组件字典（渲染管线与各脚本共用的加载口径）。

    output_size/spacing 决定派生键 (latent_shape 等); 组件本身尺寸无关
    (256/384 同一 bundle 实测可用)。ConfigParser 顺序: read_config →
    覆盖 bundle_root/output_size_*/spacing_* → 先 get_parsed_content('imports')
    再碰组件。
    """
    bundle_root = os.path.abspath(bundle_root)
    cfg_path = os.path.join(bundle_root, "configs", "inference.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"bundle inference.json 不存在: {cfg_path}")
    # bundle 脚本 (rectified_flow) 需可导入
    if bundle_root not in sys.path:
        sys.path.insert(0, bundle_root)

    cp = ConfigParser()
    cp.read_config(cfg_path)
    cp.config["bundle_root"] = bundle_root
    cp.config["output_size_xy"] = int(output_size[0])
    cp.config["output_size_z"] = int(output_size[2])
    cp.config["spacing_xy"] = float(spacing[0])
    cp.config["spacing_z"] = float(spacing[2])

    cp.get_parsed_content("imports")
    cp.get_parsed_content("load_autoencoder")
    cp.get_parsed_content("load_diffusion")
    cp.get_parsed_content("load_controlnet")

    return {
        "autoencoder": cp.get_parsed_content("autoencoder"),
        "diffusion_unet": cp.get_parsed_content("diffusion_unet"),
        "controlnet": cp.get_parsed_content("controlnet"),
        "scale_factor": cp.get_parsed_content("scale_factor"),
        "noise_scheduler": cp.get_parsed_content("noise_scheduler"),
        "latent_shape": tuple(int(v) for v in cp.get_parsed_content("latent_shape")),
        # 解码滑窗默认 (潜空间尺度): cp 只在本函数存活, 配置值随字典带出
        "sw_infer_size": cp.config.get(
            "autoencoder_sliding_window_infer_size", (48, 48, 48)
        ),
        "sw_infer_overlap": float(
            cp.config.get("autoencoder_sliding_window_infer_overlap", 0.4)
        ),
    }


class MaisiPipeline:
    """加载并持有 MAISI 三个组件 (自编码器、扩散网络、ControlNet), 按标签图渲染。"""

    def __init__(
        self,
        bundle_root,
        device=None,
        output_size=(256, 256, 256),
        spacing=(1.5, 1.5, 1.5),
        num_inference_steps=30,
        sw_size=None,
        sw_overlap=None,
        controlnet_ckpt=None,
    ):
        self.bundle_root = os.path.abspath(bundle_root)
        self.device = (
            torch.device(device)
            if device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type != "cuda":
            raise RuntimeError(
                f"渲染需 CUDA/NPU (经 transfer_to_npu 兼容层); 当前设备 {self.device}。"
            )
        self.output_size = tuple(output_size)
        self.spacing = tuple(spacing)
        self.num_inference_steps = int(num_inference_steps)
        # sw_* 为解码滑窗 roi, 尺度是潜空间 (= 输出尺寸 1/4), 不是图像空间;
        # None → 读 bundle 的 autoencoder_sliding_window_infer_*
        self.sw_size = tuple(int(v) for v in sw_size) if sw_size else None
        self.sw_overlap = float(sw_overlap) if sw_overlap is not None else None
        self._load_components()
        # GroupNorm 融合补丁默认开启: MAISI_GN_OPT 环境旋钮, 见 _maybe_arm_gn_patch
        self._maybe_arm_gn_patch()
        # 可选: 微调 ControlNet ckpt 加载 (VAE/扩散主干不动)
        if controlnet_ckpt:
            # 自产可信 ckpt; weights_only=False 固定旧语义 (torch>=2.6 默认翻转):
            # NPU 机存出的 state_dict 带 torch_npu.npu._format.Format 类全局,
            # weights_only 白名单拒载 (实测)
            sd = torch.load(controlnet_ckpt, map_location="cpu", weights_only=False)
            self.controlnet.load_state_dict(sd)
            self.controlnet.to(self.device)

    @classmethod
    def from_bundle(cls, bundle_root, **kwargs):
        return cls(bundle_root, **kwargs)

    def _load_components(self):
        """按本次 output_size/spacing 取组件 (共享加载器, 见 load_bundle_components)。"""
        comps = load_bundle_components(self.bundle_root, self.output_size, self.spacing)
        self.autoencoder = comps["autoencoder"]
        self.diffusion_unet = comps["diffusion_unet"]
        self.controlnet = comps["controlnet"]
        self.scale_factor = comps["scale_factor"]
        self.noise_scheduler = comps["noise_scheduler"]
        self.latent_shape = comps["latent_shape"]

        # 解码滑窗 (潜空间尺度): 默认取 bundle 配置 (加载器随 comps 带出),
        # 且每维不超过潜空间尺寸 (roi 超过潜空间会退化为单窗整块解码
        # → 24GB 显存 OOM, 已实测)
        if self.sw_size is None:
            v = comps["sw_infer_size"]
            self.sw_size = (
                (int(v),) * 3 if isinstance(v, int) else tuple(int(x) for x in v)
            )
        if self.sw_overlap is None:
            self.sw_overlap = comps["sw_infer_overlap"]
        latent_dims = self.latent_shape[-3:]
        self.sw_size = tuple(min(s, d) for s, d in zip(self.sw_size, latent_dims))

    def _maybe_arm_gn_patch(self):
        """GroupNorm 融合补丁默认开启（MAISI_GN_OPT 环境旋钮）。

        scripts/gn_patch 可逆补丁 (MaisiGroupNorm3D 类级 forward 换
        F.group_norm 融合 + GN 权重一次性 fp16 + 全模块关 save_mem):
        910C 四组对照 decode 69.3→25.6s (−63%)、对原路逐对 MAE 0.057HU、
        峰值显存 18.19GB 不变; 三种子复验 0.055-0.058HU。默认开
        (=1 → native16_noec); MAISI_GN_OPT=0 关闭走原路; 其余值按补丁模式名
        解析 (orig/orig_noec/native16/native16_noec/lift32)。arm 失败只
        告警不中断 (渲染走原路), 验证以管线日志本行 + decode_s 为准。
        """
        mode = os.environ.get("MAISI_GN_OPT", "1").strip() or "1"
        if mode == "0":
            return
        if mode == "1":
            mode = "native16_noec"
        try:
            _repo = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            _scripts = os.path.join(_repo, "scripts")
            if _scripts not in sys.path:
                sys.path.append(_scripts)
            import gn_patch as _P

            n_mods = _P.arm(self.autoencoder, mode)
            print(f"[pipeline] gn_patch on mode={mode} gn_modules={n_mods}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(
                f"[pipeline] gn_patch arm 未生效, 渲染走原路: {type(e).__name__}: {e}",
                flush=True,
            )

    @torch.no_grad()
    def sample_from_label(self, label, seed=None, return_time=False):
        """label: sitk.Image 或 (uint8 ZYX ndarray, origin, spacing)。

        条件轴序为 (R,A,S) —— 与 bundle read_mask_information
        (LoadImaged + Orientationd RAS) 同口径; 立方体下形状不报错但解剖
        会被转置, 故须按文件 direction 显式重排 (2026-09-24 修复)。
        返回 (HU CT ZYX float32 ndarray, 标签 ZYX ndarray), 存储序同输入。
        """
        import SimpleITK as sitk

        if isinstance(label, sitk.Image):
            label_img = label
            label_zyx = sitk.GetArrayFromImage(label_img)
            spc_xyz = label_img.GetSpacing()
            dir_lps = np.asarray(label_img.GetDirection(), dtype=float)
        else:
            # 数组约定: ZYX, 轴 (x,y,z)=(R+,A+,S+), 头按 RAS 声明
            label_zyx, origin, spc = label
            spc_xyz = (spc[0], spc[1], spc[2])
            dir_lps = np.asarray((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
        label_zyx = np.asarray(label_zyx, dtype=np.uint8)

        # 条件轴序 (R,A,S): 见模块级 to_ras_array 说明
        label_ras = to_ras_array(label_zyx, dir_lps).astype(np.uint8)

        # 标签体空间尺寸须等于 output_size; 否则先在上游重采样 (此处不隐式缩放)
        if label_ras.shape != tuple(self.output_size):
            raise ValueError(
                f"标签尺寸 {label_ras.shape} (R,A,S) 与 output_size "
                f"{tuple(self.output_size)} 不一致; 请先在上游重采样对齐"
            )

        device = self.device
        if seed is not None:
            torch.manual_seed(int(seed))
        combine = torch.from_numpy(label_ras).unsqueeze(0).unsqueeze(0).to(device)
        modality = torch.ones(1, device=device, dtype=torch.long)  # ct = 1
        # spacing ×1e2: 训练链 (utils.py transform) 与 bundle 采样链
        # (sample.py read_mask_information / :856) 均为此口径
        spacing_t = torch.tensor(
            [
                [
                    float(spc_xyz[0]) * 1e2,
                    float(spc_xyz[1]) * 1e2,
                    float(spc_xyz[2]) * 1e2,
                ]
            ],
            device=device,
            dtype=torch.float32,
        )

        timings = {}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            t0 = time.time()
            control_cond = binarize_labels(combine.long()).half()
            # 噪声 CPU 生成再拷设备: randn 无 device 参数本就在 CPU 生成——
            # 此处显式锁死该口径, 与旧码逐位一致 (无口径切换)。
            # 跨平台同种子 A/B 依赖 CPU RNG 源 (NPU/GPU 随机数不同源);
            # 但 CPU 生成同种子确定 ≠ 跨 torch 版本同源 (torch 2.5.1 vs
            # 2.10 哈希不等, 实测)——逐位对齐须 latents npy 显式注入
            latents = (
                torch.randn([1] + list(self.latent_shape), device="cpu")
                .half()
                .to(device)
            )

            self.noise_scheduler.set_timesteps(
                num_inference_steps=self.num_inference_steps,
                input_img_size=torch.prod(torch.tensor(self.latent_shape[-3:])),
            )
            steps = self.noise_scheduler.timesteps
            next_steps = torch.cat((steps[1:], torch.tensor([0], dtype=steps.dtype)))
            for t, next_t in tqdm(
                zip(steps, next_steps), total=len(steps), disable=False
            ):
                t_batch = torch.Tensor((float(t),)).to(device)
                down_res, mid_res = self.controlnet(
                    x=latents,
                    timesteps=t_batch,
                    controlnet_cond=control_cond,
                    class_labels=modality,
                )
                v = self.diffusion_unet(
                    x=latents,
                    timesteps=t_batch,
                    spacing_tensor=spacing_t,
                    class_labels=modality,
                    down_block_additional_residuals=down_res,
                    mid_block_additional_residual=mid_res,
                )
                latents, _ = self.noise_scheduler.step(
                    v, t, latents, next_timestep=next_t
                )
            timings["diffusion_s"] = time.time() - t0
            del v
            torch.cuda.empty_cache()

            # 自编码器滑窗解码 (计算在 GPU、拼接在 CPU)
            recon = _ReconModel(self.autoencoder, self.scale_factor).to(device)
            # 窗批并行 (910C 实测: 潜空间窗 48 峰值 18.2GB/61.27GB, 单窗 1.10s
            # 吃不满 AICore; MAISI_SW_BATCH 旋钮默认 1=原行为, 对照时注入
            # MAISI_SW_BATCH=4)
            _sw_batch = max(1, int(os.environ.get("MAISI_SW_BATCH", "1")))
            inferer = SlidingWindowInferer(
                roi_size=self.sw_size,
                sw_batch_size=_sw_batch,
                mode="gaussian",
                progress=True,
                overlap=self.sw_overlap,
                device=torch.device("cpu"),
                sw_device=device,
            )
            t0 = time.time()
            img = inferer(inputs=latents, network=recon)
            img = torch.clip(img, 0.0, 1.0).cpu()
            timings["decode_s"] = time.time() - t0

        # [0,1] → HU [-1000,1000]
        ct_ras = img[0, 0].numpy() * 2000.0 - 1000.0
        # 标签外的背景统一为 -1000 (与 bundle crop_img_body_mask 同口径)
        ct_ras[label_ras == 0] = -1000.0
        # (R,A,S) → 输入存储序 ZYX
        ct = np.ascontiguousarray(from_ras_array(ct_ras, dir_lps))
        if return_time:
            return ct, label_zyx, timings
        return ct, label_zyx
