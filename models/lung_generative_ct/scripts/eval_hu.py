#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple HU readout for a generated CT + label (no TotalSegmentator).

Usage:
  python scripts/eval_hu.py --ct /tmp/toy_ct.nii.gz --label /tmp/toy_label.nii.gz
  python scripts/eval_hu.py --ct ... --label ... --json /tmp/hu.json
"""

import argparse
import json

import numpy as np
import SimpleITK as sitk

CLASSES = {
    "trachea": 57,
    "airway_below_carina": 132,
    "lul": 28,
    "lll": 29,
    "rul": 30,
    "rml": 31,
    "rll": 32,
    "heart": 115,
    "aorta": 6,
    "esophagus": 11,
    "pulmonary_vein": 119,
}


def stats(hu, mask):
    v = hu[mask]
    if v.size == 0:
        return None
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "mean": float(np.mean(v)),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    ct = sitk.ReadImage(a.ct)
    lab = sitk.ReadImage(a.label)
    hu = sitk.GetArrayFromImage(ct).astype(np.float32)
    lb = sitk.GetArrayFromImage(lab).astype(np.int32)
    if hu.shape != lb.shape:
        raise SystemExit(f"shape mismatch: CT {hu.shape} vs label {lb.shape}")
    if not np.allclose(ct.GetSpacing(), lab.GetSpacing(), atol=1e-4):
        print(
            f"[warn] spacing differs: CT {ct.GetSpacing()} vs label {lab.GetSpacing()}"
        )

    out = {
        "ct": a.ct,
        "label": a.label,
        "shape": list(hu.shape),
        "spacing": list(ct.GetSpacing()),
        "classes": {},
    }
    for name, value in CLASSES.items():
        out["classes"][name] = stats(hu, lb == value)
    out["classes"]["background"] = stats(hu, lb == 0)

    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
