# Examples

本目录**不包含患者数据**。用 `scripts/make_toy_label.py` 生成一个 toy 标签：

```bash
python scripts/make_toy_label.py --size 256 --spacing 1.5 --out examples/toy_label_256.nii.gz
python scripts/make_toy_label.py --size 512 --spacing 1.0 --out examples/toy_label_512.nii.gz
```

然后：

```bash
python scripts/render.py --bundle models/maisi/maisi_ct_generative \
  --label examples/toy_label_256.nii.gz \
  --output-size 256 --spacing 1.5 --steps 30 --seed 0 --sw-size 48 \
  --out outputs/toy_ct_256.nii.gz

python scripts/eval_hu.py --ct outputs/toy_ct_256.nii.gz --label examples/toy_label_256.nii.gz

# 512³（单 die 64GB 级已验证主路：sw48；GroupNorm 补丁默认开，MAISI_GN_OPT=0 可回原路）
python scripts/render.py --bundle models/maisi/maisi_ct_generative \
  --label examples/toy_label_512.nii.gz \
  --output-size 512 --spacing 1.0 --steps 30 --seed 0 --sw-size 48 \
  --out outputs/toy_ct_512.nii.gz
```

**注意**：
- toy 标签是几何形状（肺叶椭球 + 气管/气道圆柱 + 心脏/主动脉），**不是解剖真值**；
- 只用于冒烟/管线验证，不用于论文数字；
- 真实 benchmark 请用公开数据（如 LIDC-IDRI）或本单位脱敏标签，并遵守数据许可；
- 不要提交 `toy_label_*.nii.gz` 到仓库（根 `.gitignore` 已忽略 `examples/*.nii.gz`）。
