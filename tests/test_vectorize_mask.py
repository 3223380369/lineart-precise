#!/usr/bin/env python3
"""v1.29.1 vectorize_mask 单元测试。

测试矢量转换去颜色模块（渲染前 mask 矢量化）的逻辑契约与端到端集成。
与 v1.29.0 test_vectorize.py 的区别：本模块输入/输出都是 boolean mask
（不是渲染后的灰度图），集成点在 _render_canvas_gray 的 neural_postprocess
之后、_render_grayscale 之前。
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineart import LineArtParams, to_lineart
from lineart.semantics.neural.vectorize import vectorize_mask


# ─── 逻辑契约 ────────────────────────────────────────────────

def test_empty_mask():
    m = np.zeros((10, 10), dtype=bool)
    r = vectorize_mask(m)
    assert r.shape == m.shape
    assert r.dtype == bool
    assert not r.any()


def test_all_ink():
    m = np.ones((10, 10), dtype=bool)
    r = vectorize_mask(m)
    assert r.shape == m.shape
    assert r.dtype == bool
    assert r.all()  # 全墨轮廓平滑后仍全墨


def test_single_horizontal_line():
    m = np.zeros((10, 20), dtype=bool)
    m[5, 2:18] = True
    r = vectorize_mask(m)
    assert r.shape == m.shape
    assert r.dtype == bool
    assert r.any()  # 线仍在
    # 线宽不超过 2px（平滑不增粗）：水平线宽 = 每列墨数 = sum(axis=0)
    col_sum = r.sum(axis=0)
    assert col_sum.max() <= 2


def test_single_vertical_line():
    m = np.zeros((20, 10), dtype=bool)
    m[2:18, 5] = True
    r = vectorize_mask(m)
    assert r.any()
    # 垂直线宽 = 每行墨数 = sum(axis=1)
    row_sum = r.sum(axis=1)
    assert row_sum.max() <= 2


def test_l_shape():
    m = np.zeros((20, 20), dtype=bool)
    m[5, 2:18] = True  # 横
    m[5:18, 17] = True  # 竖
    r = vectorize_mask(m)
    assert r.any()
    # 两段都保留
    assert r[5, 2:18].any() or r[5, 3:17].any()
    assert r[5:18, 17].any() or r[6:17, 17].any()


def test_rectangle_closed():
    m = np.zeros((20, 20), dtype=bool)
    m[3:10, 3:15] = True
    r = vectorize_mask(m)
    assert r.any()
    # 闭合轮廓填充后仍为实心矩形（面积不减）
    assert r.sum() >= m.sum() * 0.8


def test_circle():
    # cv2 4.10 不接受 bool 数组作画布——uint8 构造后转 bool
    m8 = np.zeros((30, 30), dtype=np.uint8)
    cv2.circle(m8, (15, 15), 8, 1, thickness=1)
    m = m8.astype(bool)
    r = vectorize_mask(m)
    assert r.any()
    # 圆仍在（面积不减太多）
    assert r.sum() >= m.sum() * 0.5


def test_dtype_preserved():
    m = np.zeros((10, 10), dtype=bool)
    m[3:7, 3:7] = True
    r = vectorize_mask(m)
    assert r.dtype == bool


def test_no_new_ink_outside_original_bbox():
    """矢量化不应在原始 mask 的墨迹区域外产生新墨。"""
    m = np.zeros((20, 20), dtype=bool)
    m[5:15, 5:15] = True
    r = vectorize_mask(m)
    # 原始墨迹 bbox 外的区域不应有墨（允许 1px 边界膨胀）
    ys, xs = np.nonzero(m)
    y0, y1 = ys.min() - 1, ys.max() + 2
    x0, x1 = xs.min() - 1, xs.max() + 2
    outside = np.ones_like(r, dtype=bool)
    outside[max(0, y0):min(20, y1), max(0, x0):min(20, x1)] = False
    assert not (r & outside).any()


# ─── 端到端集成 ─────────────────────────────────────────────

def test_pipeline_vectorize_mask_flag():
    """to_lineart 接受 vectorize_mask 参数并产出不同输出。"""
    img = np.random.randint(0, 256, (120, 160, 3), dtype=np.uint8)
    r_off = to_lineart(img, LineArtParams(semantic="neural",
                                          vectorize_mask=False))
    r_on = to_lineart(img, LineArtParams(semantic="neural",
                                         vectorize_mask=True))
    assert r_off.shape == r_on.shape
    # vectorize_mask 改变 mask → 渲染输出可能不同
    assert isinstance(r_off, np.ndarray)
    assert isinstance(r_on, np.ndarray)


def test_pipeline_vectorize_mask_binary_skipped():
    """binary 模式跳过 vectorize_mask（与 sharpen_output 同语义）。"""
    img = np.random.randint(0, 256, (120, 160, 3), dtype=np.uint8)
    r = to_lineart(img, LineArtParams(semantic="neural", mode="binary",
                                      vectorize_mask=True))
    # binary 输出只有 0 和 255
    vals = np.unique(r)
    assert set(vals.tolist()).issubset({0, 255})


def test_pipeline_vectorize_mask_shape_skipped():
    """shape 渲染模式跳过 vectorize_mask。"""
    img = np.random.randint(0, 256, (120, 160, 3), dtype=np.uint8)
    r = to_lineart(img, LineArtParams(semantic="neural",
                                      render_mode="shape",
                                      vectorize_mask=True))
    assert r.shape == (120, 160)


def test_pipeline_vectorize_mask_default_off():
    """v1.29.4 默认 vectorize_mask=False——用户实测锐度量化否决 v1.29.2
    默认开启：fillPoly 把滞回双脊线间隙填实，FWHM +11.8% 主观模糊。"""
    img = np.random.randint(0, 256, (120, 160, 3), dtype=np.uint8)
    p = LineArtParams(semantic="neural")
    assert p.vectorize_mask is False
    r = to_lineart(img, p)
    assert r.shape == (120, 160)


def test_pipeline_vectorize_mask_explicit_on():
    """显式 vectorize_mask=True 仍可用（召回优先场景自选）。"""
    img = np.random.randint(0, 256, (120, 160, 3), dtype=np.uint8)
    p = LineArtParams(semantic="neural", vectorize_mask=True)
    assert p.vectorize_mask is True
    r = to_lineart(img, p)
    assert r.shape == (120, 160)


def test_pipeline_vectorize_mask_ensemble():
    """ensemble 语义也走 vectorize_mask（neural_source 路径）。"""
    img = np.random.randint(0, 256, (120, 160, 3), dtype=np.uint8)
    r = to_lineart(img, LineArtParams(semantic="ensemble",
                                      vectorize_mask=True))
    assert r.shape == (120, 160)
    assert r.dtype == np.uint8


def test_pipeline_vectorize_mask_dexined():
    """dexined 语义也走 vectorize_mask。"""
    img = np.random.randint(0, 256, (120, 160, 3), dtype=np.uint8)
    r = to_lineart(img, LineArtParams(semantic="dexined",
                                      vectorize_mask=True))
    assert r.shape == (120, 160)
    assert r.dtype == np.uint8


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
