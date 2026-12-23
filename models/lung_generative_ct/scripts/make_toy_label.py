#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a synthetic 132-class toy label for MAISI smoke tests.

No patient data. The geometry is intentionally simple (ellipsoids + cylinders +
a small binary airway tree); it is NOT anatomically valid. Use a public/synthetic
label or your own de-identified label for real benchmarks.

The toy tree (trachea + recursive binary bronchi, classes 57/132) is pure
geometry with no internal data: it lets the airway condition be exercised out
of the box. --tree-gen deepens it; the renderer then failing to bring back the
fine branches is expected, and is a hands-on probe of the representation
ceiling documented in docs/BENCHMARK.md §6.

Usage:
  python scripts/make_toy_label.py --size 256 --spacing 1.5 --out /tmp/toy_label.nii.gz
  python scripts/make_toy_label.py --size 512 --spacing 1.0 --out /tmp/toy_label_512.nii.gz
  python scripts/make_toy_label.py --size 512 --spacing 1.0 --tree-gen 6 --out /tmp/toy_g6.nii.gz
"""

import argparse
import os

import numpy as np
import SimpleITK as sitk

# MAISI 132-class subset
LUL, LLL, RUL, RML, RLL = 28, 29, 30, 31, 32
TRACHEA, AIRWAY, HEART, AORTA, ESOPHAGUS = 57, 132, 115, 6, 11

BASE_N = 256
BASE_SP = 1.5


def _coords(n, sp):
    ax = (np.arange(n, dtype=np.float32) - (n - 1) / 2.0) * sp
    z, y, x = np.meshgrid(ax, ax, ax, indexing="ij")
    return x, y, z


def _ellipsoid(label, x, y, z, center, radii, value):
    cx, cy, cz = center
    rx, ry, rz = radii
    m = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2 <= 1.0
    label[m] = value
    return m


def _segment_distance(px, py, pz, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab)) or 1.0
    t = ((px - a[0]) * ab[0] + (py - a[1]) * ab[1] + (pz - a[2]) * ab[2]) / denom
    t = np.clip(t, 0.0, 1.0)
    qx = a[0] + t * ab[0]
    qy = a[1] + t * ab[1]
    qz = a[2] + t * ab[2]
    return np.sqrt((px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2)


def _cyl_axis_range(lo, hi, n, sp):
    """mm range -> array index range (centered grid)."""
    i0 = max(0, int(np.floor(lo / sp + (n - 1) / 2.0)) - 2)
    i1 = min(n, int(np.ceil(hi / sp + (n - 1) / 2.0)) + 2)
    return i0, i1


def _cylinder(label, x, y, z, a, b, radius, value):
    """Draw a cylinder between a and b (mm), only inside its bbox.

    `label` and `x/y/z` are (Z, Y, X); `a/b` are (x, y, z) in mm.
    """
    n = label.shape[0]
    sp = BASE_SP
    lo = np.minimum(a, b) - radius
    hi = np.maximum(a, b) + radius
    iz0, iz1 = _cyl_axis_range(lo[2], hi[2], n, sp)
    iy0, iy1 = _cyl_axis_range(lo[1], hi[1], n, sp)
    ix0, ix1 = _cyl_axis_range(lo[0], hi[0], n, sp)
    xs = x[iz0:iz1, iy0:iy1, ix0:ix1]
    ys = y[iz0:iz1, iy0:iy1, ix0:ix1]
    zs = z[iz0:iz1, iy0:iy1, ix0:ix1]
    d = _segment_distance(xs, ys, zs, np.asarray(a, float), np.asarray(b, float))
    sub = label[iz0:iz1, iy0:iy1, ix0:ix1]
    sub[d <= radius] = value


def _grow_airway(label, x, y, z, p, direction, length, radius, gen, max_gen):
    direction = np.asarray(direction, float)
    direction /= np.linalg.norm(direction) + 1e-9
    q = np.asarray(p, float) + direction * length
    _cylinder(label, x, y, z, p, q, max(1.2, radius), AIRWAY)
    if gen >= max_gen:
        return
    # two child directions: rotate around a perpendicular axis
    ref = (
        np.array([0.0, 0.0, 1.0])
        if abs(direction[2]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(direction, ref)
    u /= np.linalg.norm(u) + 1e-9
    for sign in (-1.0, 1.0):
        ang = np.deg2rad(28.0) * sign
        d = direction * np.cos(ang) + u * np.sin(ang)
        _grow_airway(
            label,
            x,
            y,
            z,
            q,
            d,
            length * 0.72,
            max(1.2, radius * 0.72),
            gen + 1,
            max_gen,
        )


def build_base(tree_gen=4):
    x, y, z = _coords(BASE_N, BASE_SP)
    label = np.zeros((BASE_N, BASE_N, BASE_N), dtype=np.uint8)

    # lungs (left: x<0, right: x>0)
    m = _ellipsoid(label, x, y, z, (-70, 0, 0), (55, 95, 105), LUL)
    label[(z < 0) & m] = LLL
    m = _ellipsoid(label, x, y, z, (70, 0, 0), (60, 100, 110), RUL)
    label[(z < 30) & m] = RML
    label[(z < -30) & m] = RLL

    # mediastinum
    _ellipsoid(label, x, y, z, (10, -25, -10), (45, 40, 55), HEART)
    _cylinder(label, x, y, z, (-15, -45, 105), (-15, -45, -40), 5.0, ESOPHAGUS)
    _cylinder(label, x, y, z, (20, -60, 100), (20, -60, -50), 10.0, AORTA)

    # trachea + a small binary tree
    _cylinder(label, x, y, z, (0, 0, 120), (0, 0, 0), 9.0, TRACHEA)
    _grow_airway(label, x, y, z, (0, 0, 0), (-0.9, 0.0, -0.2), 30.0, 7.0, 0, tree_gen)
    _grow_airway(label, x, y, z, (0, 0, 0), (0.9, 0.0, -0.2), 30.0, 7.0, 0, tree_gen)
    return label


def _to_sitk(arr, n, sp):
    img = sitk.GetImageFromArray(arr.astype(np.uint8))
    img.SetSpacing((sp, sp, sp))
    img.SetDirection((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
    half = (n - 1) / 2.0 * sp
    img.SetOrigin((half, half, -half))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256, choices=[256, 512])
    ap.add_argument("--spacing", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--tree-gen",
        type=int,
        default=4,
        help="airway tree generations (default 4; 5-8 adds finer "
        "branches to probe the representation ceiling, see "
        "docs/BENCHMARK.md §6)",
    )
    a = ap.parse_args()
    if not 1 <= a.tree_gen <= 8:
        ap.error("--tree-gen must be in 1..8")
    sp = a.spacing if a.spacing is not None else (1.5 if a.size == 256 else 1.0)

    base = build_base(a.tree_gen)
    img = _to_sitk(base, BASE_N, BASE_SP)

    if a.size != BASE_N or abs(sp - BASE_SP) > 1e-6:
        half = (a.size - 1) / 2.0 * sp
        img = sitk.Resample(
            img,
            (a.size, a.size, a.size),
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            (half, half, -half),
            (sp, sp, sp),
            (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0),
            0,
            sitk.sitkUInt8,
        )

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    sitk.WriteImage(img, a.out)
    vals, counts = np.unique(sitk.GetArrayFromImage(img), return_counts=True)
    keep = [(int(v), int(c)) for v, c in zip(vals, counts) if 0 < v <= 132]
    print(
        f"[done] {a.out} size={a.size} spacing={sp} tree_gen={a.tree_gen} classes={keep}"
    )


if __name__ == "__main__":
    main()
