# -*- coding: utf-8 -*-
"""build_label —— TS 两任务分割目录 → MAISI 132 类全背景条件标签。

真实 CT 走渲染链的输入制备工具: 对同一例、与原始 CT 同网格的两个
TotalSegmentator 产物目录做类值映射与合成, 输出 MAISI ControlNet 的
132 类条件标签（语义子集见 configs/label_map.json）。

输入: 同一例、与原始 CT 同网格的两个 TotalSegmentator 产物目录——
  dseg  = -ta total --fast（肺叶、气管、心脏及其余可映射器官/骨; --fast=README
        口径, 与默认形态产物同构、精度耗时不同, 见 docs/WEIGHTS.md §2）
  lvseg = -ta lung_vessels（隆突以下气道 lung_airways、肺静脉 lung_veins）

类值来源（两处, 均为公开数据）:
  语义键（trachea/airway_below_carina/lung_lobes/heart/pulmonary_vein）:
    包内 configs/label_map.json（可用 label_map_path 覆盖）;
  全量 132 类词典 bundle_132:
    若 label_map json 自带 "bundle_132" 则直接用; 否则读 MONAI bundle 的
    <bundle_root>/configs/label_dict.json（名称→值, 随 bundle 权重分发）。

写入顺序 (后写覆盖先写): 上下文类按类值升序 → 五叶 → 心脏 → 肺静脉
(lvseg lung_veins ∪ dseg pulmonary_vein) → 隆突以下气道 132 → 气管 57;
include_body=True 时追加体部包络类 200（形态学构建, 见 add_body_envelope）。
TS 类名按 token 移位规则匹配 bundle 名称（left/right 后缀或中缀移前缀）,
不匹配者跳过并返回清单。

用法（工作目录=包根）:
  python -X utf8 scripts/build_label.py \
    --dseg <ts_total_dir> --lvseg <ts_lung_vessels_dir> \
    --out examples/case_label.nii.gz --include-body
"""

import json
import os

import numpy as np
import SimpleITK as sitk

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# TS total 结构名 → maisi 标签配置中的肺叶键
_LOBE_TO_CFG = {
    "lung_upper_lobe_left": "lul",
    "lung_lower_lobe_left": "lll",
    "lung_upper_lobe_right": "rul",
    "lung_middle_lobe_right": "rml",
    "lung_lower_lobe_right": "rll",
}

# TS 文件名 → 132 类名的少量别名 (token 移位规则覆盖不了的)
_TS_ALIASES = {"urinary_bladder": "bladder"}


def _load_labels(label_map_path=None, bundle_root="models/maisi/maisi_ct_generative"):
    """语义键读包内 configs/label_map.json; bundle_132 缺省时读 bundle
    configs/label_dict.json（公开 MONAI bundle 文件, 名称→值）。"""
    p = label_map_path or os.path.join(_PKG_ROOT, "configs", "label_map.json")
    with open(p, encoding="utf-8") as f:
        labels = json.load(f)
    if not labels.get("bundle_132"):
        ld = os.path.join(bundle_root, "configs", "label_dict.json")
        if not os.path.exists(ld):
            raise ValueError(
                '全背景构建需 132 类全量词典: label_map 缺 "bundle_132" 且 '
                f"bundle label_dict.json 不存在: {ld} (先下载 bundle 权重)"
            )
        with open(ld, encoding="utf-8") as f:
            labels["bundle_132"] = json.load(f)
    return labels


def _ts_stem_to_132(stem, bundle_132):
    """TS per-class 文件名 → 132 类值 (None = 无对应, 跳过)。

    命名差异规则化处理: TS 用 left/right 后缀或中缀 (kidney_left / rib_left_1),
    bundle 词典用前缀 (left kidney / left rib 1) —— 移 token 到前缀后以空格
    连接直查; 无 left/right 者原样直查 (vertebrae_L5 → "vertebrae L5")。
    """
    name = _TS_ALIASES.get(stem, stem)
    toks = name.split("_")
    for side in ("left", "right"):
        if side in toks:
            toks = [side] + [t for t in toks if t != side]
            break
    return bundle_132.get(" ".join(toks))


def _read_mask(d, stem):
    p = os.path.join(d, f"{stem}.nii.gz")
    if not os.path.exists(p):
        return None
    return sitk.GetArrayFromImage(sitk.ReadImage(p)) > 0


def _reference_image(lvseg_dir, dseg_dir):
    """取同网格任一 per-class nii 作几何参照 (含 origin/direction)。"""
    for d, name in ((lvseg_dir, "lung_airways"), (dseg_dir, "trachea")):
        p = os.path.join(d, f"{name}.nii.gz")
        if os.path.exists(p):
            return sitk.ReadImage(p)
    return None


def add_body_envelope(label_arr, close_radius_vox=12, skin_radius_vox=2):
    """全背景标签 → 加体部包络类 200。

    背景: bundle 掩膜库条件含体部包络类 200（label_dict 无此类, 但库掩膜/
    有效训练词汇有; binarize(200)=位平面{3,5,6}）, 渲染为中位约 -73 HU 体壁。
    缺它则 FOV 大片未解释空间, 肺/气道渲染显著退化（实测加 200 后肺实质
    HU 与气管 HU 对齐库掩膜渲染质量）。
    构建: 全类并集 → 闭运算桥接肋间隙/软组织间隙 → 补洞 → 外扩皮肤缘 →
    只写入原为零处 (脏器类不动)。close/skin 半径为算法参数 (体素, 默认 12/2;
    物理尺寸随网格间距, 1.0 mm 网格上为 12/2 mm)。
    """
    from scipy import ndimage

    out = label_arr.copy()
    u = out > 0
    # 腐蚀会把距数组边界面 < 半径的体素全部消去: 任一轴深度 ≤ 2×半径 →
    # 包络恒为空 (小网格合成测试会踩到); 真实 CT 尺寸不受影响。
    if any(d <= 2 * int(close_radius_vox) for d in out.shape):
        print(
            f"[label] 警告: 网格 {out.shape} 深度不足闭运算半径 "
            f"{close_radius_vox} 的两倍, 体部包络将为空"
        )
    st = ndimage.generate_binary_structure(3, 1)
    closed = ndimage.binary_closing(
        u, structure=ndimage.iterate_structure(st, int(close_radius_vox))
    )
    filled = ndimage.binary_fill_holes(closed)
    skin = ndimage.binary_dilation(
        filled, structure=ndimage.iterate_structure(st, int(skin_radius_vox))
    )
    out[skin & ~u] = 200
    return out


def build_full_context_image(
    dseg_dir,
    lvseg_dir,
    label_map_path=None,
    include_body=False,
    bundle_root="models/maisi/maisi_ct_generative",
):
    """TS 两任务全部可映射类 → 132 类全背景条件标签 (img, drawn, skipped)。

    背景: 真实形状稀疏条件（仅少数器官类）超出 ControlNet 训练分布, 渲染
    退化为软组织; bundle 成功例的实际条件是掩膜库全器官多类标签——
    read_mask_information 加载整个 pseudo_label, filter_mask_with_organs
    只过滤存盘产物、不过滤条件。故条件须全解剖背景 (器官+骨+血管)。
    """
    labels = _load_labels(label_map_path, bundle_root)
    b132 = labels.get("bundle_132")
    if not b132:
        raise ValueError('标签映射缺 "bundle_132" 全量词典 (全背景构建必需)')

    ref = _reference_image(lvseg_dir, dseg_dir)
    if ref is None:
        raise ValueError(f"找不到 per-class nii 作几何参照: {dseg_dir} / {lvseg_dir}")
    shape = sitk.GetArrayFromImage(ref).shape

    # 1) 上下文类: dseg 全部可映射文件, 类值升序 (骨覆盖器官边缘、血管肌肉依次)
    pairs = []
    skipped = []
    for fn in sorted(os.listdir(dseg_dir)):
        if not fn.endswith(".nii.gz"):
            continue
        stem = fn[: -len(".nii.gz")]
        v = _ts_stem_to_132(stem, b132)
        if v is None:
            skipped.append(stem)
            continue
        pairs.append((v, stem))
    out = np.zeros(shape, dtype=np.uint8)
    drawn = []
    for v, stem in sorted(pairs):
        m = _read_mask(dseg_dir, stem)
        if m is None or m.shape != shape:
            raise ValueError(f"上下文类网格不一致/缺失: {stem} ({dseg_dir})")
        out[m] = v
        if m.any():
            drawn.append(stem)

    # 2) 五叶 → 心脏 → 肺静脉 (∪ dseg pulmonary_vein) → 132 (去气管) → 57
    lobe_ids = labels["lung_lobes"]
    for ts_name, cfg_key in _LOBE_TO_CFG.items():
        m = _read_mask(dseg_dir, ts_name)
        if m is None or not m.any():
            raise ValueError(f"全背景构建缺肺叶: {ts_name} ({dseg_dir})")
        out[m] = lobe_ids[cfg_key]
    heart = _read_mask(dseg_dir, "heart")
    if heart is None or not heart.any():
        raise ValueError(f"全背景构建缺心脏: heart ({dseg_dir})")
    out[heart] = labels["heart"]
    veins = _read_mask(lvseg_dir, "lung_veins")
    pv_dseg = _read_mask(dseg_dir, "pulmonary_vein")
    v_union = (
        (veins | pv_dseg)
        if (veins is not None and pv_dseg is not None)
        else (veins if veins is not None else pv_dseg)
    )
    if v_union is not None and v_union.shape == shape:
        out[v_union] = labels["pulmonary_vein"]
    airway = _read_mask(lvseg_dir, "lung_airways")
    trachea = _read_mask(dseg_dir, "trachea")
    if airway is None or not airway.any():
        raise ValueError(f"全背景构建缺气道: lung_airways ({lvseg_dir})")
    if trachea is None or not trachea.any():
        raise ValueError(f"全背景构建缺气管: trachea ({dseg_dir})")
    out[airway & ~trachea] = labels["airway_below_carina"]
    out[trachea] = labels["trachea"]

    if include_body:
        out = add_body_envelope(out)
        drawn = drawn + ["body_200(形态学)"]

    img = sitk.GetImageFromArray(out)
    img.CopyInformation(ref)
    return img, drawn, skipped


def main():
    import argparse

    ap = argparse.ArgumentParser(
        description="TS 两任务分割目录 → 132 类条件标签 (MAISI 渲染输入)"
    )
    ap.add_argument("--dseg", required=True, help="TotalSegmentator -ta total 输出目录")
    ap.add_argument(
        "--lvseg", required=True, help="TotalSegmentator -ta lung_vessels 输出目录"
    )
    ap.add_argument("--out", required=True, help="输出标签 nii.gz")
    ap.add_argument(
        "--label-map", default=None, help="语义键 json; 缺省包内 configs/label_map.json"
    )
    ap.add_argument(
        "--bundle",
        default="models/maisi/maisi_ct_generative",
        help="MONAI MAISI bundle 根 (读 label_dict.json)",
    )
    ap.add_argument(
        "--include-body", action="store_true", help="追加体部包络类 200 (全背景条件)"
    )
    a = ap.parse_args()

    img, drawn, skipped = build_full_context_image(
        a.dseg,
        a.lvseg,
        label_map_path=a.label_map,
        include_body=a.include_body,
        bundle_root=a.bundle,
    )
    d = os.path.dirname(os.path.abspath(a.out))
    if d:
        os.makedirs(d, exist_ok=True)
    sitk.WriteImage(img, a.out)
    print(f"[label] {a.out}: drawn={len(drawn)} skipped={len(skipped)}")
    print(f"[label] drawn: {', '.join(drawn)}")
    if skipped:
        print(f"[label] skipped (无 132 类对应): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
