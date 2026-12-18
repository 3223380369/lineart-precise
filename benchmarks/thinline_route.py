#!/usr/bin/env python3
"""细线截图场景路由基准（v1.30.0 标定数据源）。

CAD 截图（1-8px 工程线 + 网格背景）× 全语义对照 + 线宽梯度标定。
结论（2026-12-18）：细线域 fdog/adaptive F1 0.95-1.00 碾压 ensemble
（0.724-0.954，墨占 2.7 倍网格响应污染）；Android CAD 预设已路由
fdog（MainActivity lineart 分支）。模块级自执行，勿经 pytest。

用法:
  python3 benchmarks/thinline_route.py          # 全语义对照（1px）
  python3 benchmarks/thinline_route.py "fdog"   # 单语义
  python3 benchmarks/thinline_route.py CALIB    # 线宽梯度标定 1/2/4/8
"""
"""细线截图实验：验证"神经链下采样摧毁 1px 细线"假设。

构造真实感 CAD 截图（1920x1080：1px 黑线 + 网格背景 + 标注），
对照全部语义（ensemble / dexined / adaptive / fdog / xdog），
指标：细线召回率（GT 线像素的检出比例）+ F1 + 线宽。

假设：ensemble 神经链 480x640 下采样 → 1px 线变 0.25px 亚像素 →
看不见；adaptive/fdog 全分辨率处理 → 1px 线可见。
"""
import os
import sys

import cv2
import numpy as np

REPO = "/workspace/lineart-precise"
sys.path.insert(0, REPO)
from lineart import LineArtParams, to_lineart  # noqa: E402


def make_cad_lw(lw=1, w=1920, h=1080):
    """复用 thinline_exp 的构图，线宽参数化。"""
    img = np.full((h, w, 3), 255, np.uint8)
    img[::20, :] = 235
    img[:, ::20] = 235
    cv2.rectangle(img, (200, 150), (900, 700), (0, 0, 0), lw)
    cv2.circle(img, (550, 420), 180, (0, 0, 0), lw)
    cv2.line(img, (200, 150), (900, 700), (0, 0, 0), lw)
    cv2.line(img, (1100, 200), (1700, 200), (0, 0, 0), lw)
    cv2.line(img, (1100, 200), (1100, 800), (0, 0, 0), lw)
    cv2.line(img, (1100, 800), (1700, 800), (0, 0, 0), lw)
    cv2.line(img, (1700, 800), (1700, 200), (0, 0, 0), lw)
    cv2.ellipse(img, (1400, 500), (220, 120), 0, 0, 360, (0, 0, 0), lw)
    gt = np.zeros((h, w), np.uint8)
    cv2.rectangle(gt, (200, 150), (900, 700), 255, lw)
    cv2.circle(gt, (550, 420), 180, 255, lw)
    cv2.line(gt, (200, 150), (900, 700), 255, lw)
    cv2.line(gt, (1100, 200), (1700, 200), 255, lw)
    cv2.line(gt, (1100, 200), (1100, 800), 255, lw)
    cv2.line(gt, (1100, 800), (1700, 800), 255, lw)
    cv2.line(gt, (1700, 800), (1700, 200), 255, lw)
    cv2.ellipse(gt, (1400, 500), (220, 120), 0, 0, 360, 255, lw)
    return img, gt



def make_cad_screenshot(w=1920, h=1080):
    """真实感 CAD 截图：白底 + 浅灰网格 + 1px 黑色工程线 + 尺寸标注。"""
    img = np.full((h, w, 3), 255, np.uint8)
    # 网格背景（CAD UI 特征）：20px 网格 1px 线，灰度 225（浅）
    img[::20, :] = 235
    img[:, ::20] = 235
    # 工程图形：1px 黑线（矩形、圆、斜线、中心线）
    cv2.rectangle(img, (200, 150), (900, 700), (0, 0, 0), 1)
    cv2.circle(img, (550, 420), 180, (0, 0, 0), 1)
    cv2.line(img, (200, 150), (900, 700), (0, 0, 0), 1)
    cv2.line(img, (1100, 200), (1700, 200), (0, 0, 0), 1)
    cv2.line(img, (1100, 200), (1100, 800), (0, 0, 0), 1)
    cv2.line(img, (1100, 800), (1700, 800), (0, 0, 0), 1)
    cv2.line(img, (1700, 800), (1700, 200), (0, 0, 0), 1)
    cv2.ellipse(img, (1400, 500), (220, 120), 0, 0, 360, (0, 0, 0), 1)
    # 尺寸标注（更细的线 + 箭头）
    cv2.line(img, (1100, 160), (1700, 160), (60, 60, 60), 1)
    cv2.putText(img, "600", (1360, 150), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (60, 60, 60), 1)
    cv2.putText(img, "R180", (520, 400), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (60, 60, 60), 1)
    # GT：只有工程线（不含网格/标注——理想提取目标）
    gt = np.zeros((h, w), np.uint8)
    cv2.rectangle(gt, (200, 150), (900, 700), 255, 1)
    cv2.circle(gt, (550, 420), 180, 255, 1)
    cv2.line(gt, (200, 150), (900, 700), 255, 1)
    cv2.line(gt, (1100, 200), (1700, 200), 255, 1)
    cv2.line(gt, (1100, 200), (1100, 800), 255, 1)
    cv2.line(gt, (1100, 800), (1700, 800), 255, 1)
    cv2.line(gt, (1700, 800), (1700, 200), 255, 1)
    cv2.ellipse(gt, (1400, 500), (220, 120), 0, 0, 360, 255, 1)
    return img, gt


def edge_width_stat(img):
    """边缘截面宽度统计（判据候选）：深色像素的墨段宽度中位数。

    阈值 190：1px 抗锯齿黑线在浅底上的中心像素灰度 ~130-200，
    160 会漏检。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < 190).astype(np.uint8)
    widths = []
    rng = np.random.default_rng(0)
    h, w = img.shape[:2]
    for y in rng.integers(2, h - 2, size=200):
        row = dark[y]
        if not row.any():
            continue
        d = np.diff(row)
        starts = np.where(d == 1)[0] + 1
        ends = np.where(d == -1)[0]
        if row[0]:
            starts = np.r_[0, starts]
        if row[-1]:
            ends = np.r_[ends, len(row) - 1]
        for s, e in zip(starts, ends):
            if e > s and e - s < 60:  # 排除大块暗区
                widths.append(e - s)
    if not widths:
        return 0.0, 0
    return float(np.median(widths)), len(widths)



def line_recall(ink, gt, tol=2):
    """细线召回：ink 膨胀 tol 后覆盖 GT 线像素的比例（膨胀 ink 非 gt）。"""
    gt_b = gt > 128
    ink_d = cv2.dilate(ink.astype(np.uint8),
                       np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)).astype(bool)
    return float((ink_d & gt_b).sum()) / max(gt_b.sum(), 1)


def f1_of(ink, gt, tol=2):
    gt_b = gt > 128
    ink_b = ink.astype(bool)
    ink_d = cv2.dilate(ink.astype(np.uint8),
                       np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)).astype(bool)
    gt_d = cv2.dilate(gt_b.astype(np.uint8),
                      np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)).astype(bool)
    rec = float((ink_d & gt_b).sum()) / max(gt_b.sum(), 1)
    prec = float((ink_b & gt_d).sum()) / max(ink_b.sum(), 1)
    return 2 * rec * prec / max(rec + prec, 1e-6)


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only == "CALIB":
        for lw in (1, 2, 4, 8):
            import subprocess, json as _j
            r = subprocess.run([sys.executable, __file__, str(lw)],
                               capture_output=True, text=True)
            print(r.stdout)
        return
    img, gt = make_cad_screenshot()
    cv2.imwrite("/tmp/cad_shot.png", img)
    cv2.imwrite("/tmp/cad_gt.png", gt)
    gt_px = int((gt > 128).sum())
    print(f"CAD 截图 {img.shape[1]}x{img.shape[0]}，GT 线像素 {gt_px}")
    print(f"{'语义':18s} {'输出尺寸':>10s} {'线召回':>8s} {'F1':>8s} "
          f"{'墨占比':>8s}")
    SEMS = [
        ("ensemble(默认)", dict(semantic="ensemble")),
        ("ensemble scale2", dict(semantic="ensemble", dexined_scale="2")),
        ("dexined", dict(semantic="dexined")),
        ("dexined scale2", dict(semantic="dexined", dexined_scale="2")),
        ("adaptive", dict(semantic="adaptive")),
        ("fdog", dict(semantic="fdog")),
        ("xdog", dict(semantic="xdog")),
        ("neural", dict(semantic="neural")),
    ]
    for name, kw in SEMS:
        if only and only not in name:
            continue
        try:
            r = to_lineart(img, LineArtParams(**kw))
            ink = (r < 128).astype(np.uint8) if r.ndim == 2 else \
                (r.max(axis=2) < 128).astype(np.uint8)
            rec = line_recall(ink, gt)
            f1 = f1_of(ink, gt)
            ink_ratio = float(ink.mean())
            print(f"{name:18s} {r.shape[1]}x{r.shape[0]:>6d} "
                  f"{rec:8.3f} {f1:8.3f} {ink_ratio:8.3f}")
        except Exception as e:
            print(f"{name:18s} FAIL {type(e).__name__}: {str(e)[:60]}")


if __name__ == "__main__":
    main()
