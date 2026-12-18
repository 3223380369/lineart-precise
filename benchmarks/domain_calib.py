#!/usr/bin/env python3
"""分域标定：各图片类型 × 6 配置 → 最优配置表。

用法: python3 domain_calib.py <domain>
  photo    : BSDS500 test 30 张（GT-F1）+ 4 picsum（覆盖/FWHM）
  lineart  : picsum/lineart 4 张 + CAD 构造 1px（覆盖/FWHM）
  blueprint: blueprint 特征 3 张（覆盖/FWHM）
  art      : 4 张合成 GT（GT-F1）
"""
import glob
import os
import sys

import cv2
import numpy as np

REPO = "/workspace/lineart-precise"
sys.path.insert(0, REPO)
sys.path.insert(0, "/tmp")
from lineart import LineArtParams, to_lineart  # noqa: E402
from train_data import load_bsds_gt, load_pair, resize_pair  # noqa: E402

BSDS = "/tmp/bsds500/HMEGS-BSDS500-Dataset-main/BSDS500"
B = os.path.join(REPO, "demo", "bench")

CONFIGS = [
    ("ensemble", {"semantic": "ensemble"}),
    ("ens+prenorm", {"semantic": "ensemble", "prenorm": "adaptive"}),
    ("dexined", {"semantic": "dexined"}),
    ("fdog", {"semantic": "fdog"}),
    ("adaptive", {"semantic": "adaptive"}),
    ("xdog", {"semantic": "xdog"}),
]


def fwhm_of(out):
    ink = out < 128
    widths = []
    h, w = ink.shape
    rng = np.random.default_rng(0)
    for y in rng.integers(2, h - 2, size=min(40, h - 4)):
        row = ink[y]
        if not row.any():
            continue
        d = np.diff(row.astype(np.int8))
        starts = np.where(d == 1)[0] + 1
        ends = np.where(d == -1)[0]
        if row[0]:
            starts = np.r_[0, starts]
        if row[-1]:
            ends = np.r_[ends, len(row) - 1]
        for s, e in zip(starts, ends):
            if e > s:
                widths.append(e - s)
    return float(np.mean(widths)) if widths else 0.0


def f1_of(ink, gt, tol=2):
    gt_b = gt > 128
    ink_b = ink.astype(bool)
    if not gt_b.any() or not ink_b.any():
        return None
    ink_d = cv2.dilate(ink.astype(np.uint8),
                       np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)).astype(bool)
    gt_d = cv2.dilate(gt_b.astype(np.uint8),
                      np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)).astype(bool)
    rec = float((ink_d & gt_b).sum()) / max(gt_b.sum(), 1)
    prec = float((ink_b & gt_d).sum()) / max(ink_b.sum(), 1)
    return 2 * rec * prec / max(rec + prec, 1e-6)


def struct_recall(ink, gray, tol=2):
    """结构覆盖：Canny 参考边被 ink 覆盖的比例。"""
    edges = cv2.Canny(gray, 80, 160)
    edge_mask = edges > 0
    ink_d = cv2.dilate(ink.astype(np.uint8),
                       np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)).astype(bool)
    return float((ink_d & edge_mask).sum()) / max(edge_mask.sum(), 1)


def prep320(img):
    s = 320.0 / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    return img


def calib_photo_gt(n=30):
    """BSDS500 test 前 n 张：GT-F1。"""
    mats = sorted(glob.glob(os.path.join(BSDS, "groundTruth", "test",
                                         "*.mat")))[:n]
    acc = {c[0]: [] for c in CONFIGS}
    for mp in mats:
        img, gt = load_pair(mp.replace("groundTruth", "images")
                            .replace(".mat", ".jpg"), mp)
        if img is None or gt is None:
            continue
        img, gt = resize_pair(img, gt, (320, 320))
        # load_bsds_gt 输出 0/1——归一到 0/255 契约（f1_of 检查 >128）
        gt = (gt > 0).astype(np.uint8) * 255
        for name, kw in CONFIGS:
            r = to_lineart(img, LineArtParams(**kw))
            f = f1_of((r < 128).astype(np.uint8), gt)
            if f is not None:
                acc[name].append(f)
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def calib_cover(files):
    """无 GT 图：结构覆盖 + FWHM。"""
    acc = {c[0]: ([], []) for c in CONFIGS}
    for f in files:
        p = os.path.join(B, f)
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = prep320(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for name, kw in CONFIGS:
            r = to_lineart(img, LineArtParams(**kw))
            ink = (r < 128).astype(np.uint8)
            acc[name][0].append(struct_recall(ink, gray))
            acc[name][1].append(fwhm_of(r))
    return {k: (float(np.mean(v[0])), float(np.mean(v[1])))
            for k, v in acc.items() if v[0]}


def main():
    domain = sys.argv[1] if len(sys.argv) > 1 else "photo"
    print(f"=== 域: {domain} ===")
    if domain == "photo":
        gt_res = calib_photo_gt(30)
        print("BSDS500 test 30 张 GT-F1:")
        for k, v in gt_res.items():
            print(f"  {k:12s} {v:.3f}")
        import json
        tm = json.load(open("/tmp/type_map.json"))
        pics = tm.get("photo_picsum/photo", [])[:4]
        cov = calib_cover(pics)
        print("picsum 照片 4 张（覆盖/FWHM）:")
        for k, (s, f) in cov.items():
            print(f"  {k:12s} 覆盖={s:.3f} FWHM={f:.2f}")
    elif domain == "lineart":
        import json
        tm = json.load(open("/tmp/type_map.json"))
        pics = tm.get("photo_picsum/lineart", [])[:4]
        cov = calib_cover(pics)
        print("结构化照片 4 张（覆盖/FWHM）:")
        for k, (s, f) in cov.items():
            print(f"  {k:12s} 覆盖={s:.3f} FWHM={f:.2f}")
    elif domain == "blueprint":
        import json
        tm = json.load(open("/tmp/type_map.json"))
        pics = tm.get("photo_picsum/blueprint", [])[:3]
        cov = calib_cover(pics)
        print("蓝图特征照片 3 张（覆盖/FWHM）:")
        for k, (s, f) in cov.items():
            print(f"  {k:12s} 覆盖={s:.3f} FWHM={f:.2f}")
    elif domain == "art":
        gt_res = {}
        for stem in ["anime_manga", "ink_guofeng", "pencil_sketch",
                     "landscape_syn"]:
            img = cv2.imread(os.path.join(B, stem + ".png"), cv2.IMREAD_COLOR)
            gt = cv2.imread(os.path.join(B, stem + "_gt.png"),
                            cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = prep320(img)
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_AREA)
            for name, kw in CONFIGS:
                r = to_lineart(img, LineArtParams(**kw))
                f = f1_of((r < 128).astype(np.uint8), gt)
                if f is not None:
                    gt_res.setdefault(name, []).append(f)
        print("4 合成 GT 图均值 F1:")
        for k, v in gt_res.items():
            print(f"  {k:12s} {float(np.mean(v)):.3f}")


if __name__ == "__main__":
    main()
