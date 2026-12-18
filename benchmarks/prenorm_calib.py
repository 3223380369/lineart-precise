#!/usr/bin/env python3
"""prenorm 判据标定：渐变差占比 vs 归一化增益（F1 提升幅度）的相关性。

假设：渐变差占比高 = 灰度渐变域 = 归一化前置收益大；
硬跳变占比高 = 线条域 = 归一化有害。
用 4 GT 图 + 2 域对照测判据区分度。
"""
import os
import sys

import cv2
import numpy as np

REPO = "/workspace/lineart-precise"
sys.path.insert(0, REPO)
from lineart import LineArtParams, to_lineart  # noqa: E402
from lineart.preprocess.background import normalize_background  # noqa: E402


def grad_stats(img_bgr):
    """相邻差直方图统计（scenes.py 同式，全分辨率）。"""
    f = img_bgr.astype(np.int16)
    dh = np.abs(np.diff(f, axis=1)).max(axis=2)
    dv = np.abs(np.diff(f, axis=0)).max(axis=2)
    d = np.concatenate([dh.ravel(), dv.ravel()])
    nz = d[d > 4]
    if len(nz) < 16:
        return 0.0, 0.0
    mid = float(((nz >= 8) & (nz <= 90)).mean())
    hard = float((nz > 160).mean())
    return mid, hard


def r2v_normalize(img_bgr, method="adaptive"):
    """两阶段归一化（上轮已验证原型）。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 60, 60)
    norm, _, _ = normalize_background(img_bgr)
    norm_gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    norm_gray = cv2.bilateralFilter(norm_gray, 5, 60, 60)
    if method == "otsu":
        _, bw = cv2.threshold(norm_gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        bw = cv2.adaptiveThreshold(norm_gray, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 21, 5)
    k = np.ones((3, 3), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=1)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k, iterations=1)
    bw = cv2.GaussianBlur(bw, (3, 3), 0.6)
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)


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


CASES = ["anime_manga", "ink_guofeng", "pencil_sketch", "landscape_syn"]


def main():
    B = os.path.join(REPO, "demo", "bench")
    print(f"{'图':16s} {'渐变差':>7s} {'硬跳变':>7s} {'E0直接':>7s} "
          f"{'E2归一':>7s} {'增益':>8s}")
    for stem in CASES:
        src = cv2.imread(os.path.join(B, stem + ".png"), cv2.IMREAD_COLOR)
        gt_full = cv2.imread(os.path.join(B, stem + "_gt.png"),
                             cv2.IMREAD_GRAYSCALE)
        if src is None or gt_full is None:
            continue
        s = 640.0 / max(src.shape[:2])
        if s < 1:
            src = cv2.resize(src, (int(src.shape[1] * s),
                                   int(src.shape[0] * s)))
        gt = cv2.resize(gt_full, (src.shape[1], src.shape[0]),
                        interpolation=cv2.INTER_AREA)
        mid, hard = grad_stats(src)
        r0 = to_lineart(src, LineArtParams(semantic="ensemble"))
        f0 = f1_of((r0 < 128).astype(np.uint8), gt)
        pre = r2v_normalize(src, "adaptive")
        r2 = to_lineart(pre, LineArtParams(semantic="ensemble"))
        f2 = f1_of((r2 < 128).astype(np.uint8), gt)
        gain = (f2 - f0) if (f0 is not None and f2 is not None) else None
        print(f"{stem:16s} {mid:7.3f} {hard:7.3f} {f0:7.3f} {f2:7.3f} "
              f"{(f'{gain:+8.3f}' if gain is not None else '     --')}")


if __name__ == "__main__":
    main()
