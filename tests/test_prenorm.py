#!/usr/bin/env python3
"""v1.31.0 prenorm（R2V 式两阶段归一化前置）集成测试。

契约：默认 off 不改变行为；显式 adaptive/otsu 归一化生效；非法值
回退 off；semantic_map 路径跳过（Android ink 图已归一化）。
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineart import LineArtParams, to_lineart  # noqa: E402
from lineart.semantics.neural.prenorm import prenorm_normalize  # noqa: E402

IMG = None


def _img():
    global IMG
    if IMG is None:
        p = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "demo", "bench", "ink_guofeng.png")
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        IMG = cv2.resize(img, (320, 240))
    return IMG


def test_prenorm_default_off():
    """默认 prenorm="off"——不改变既有行为（精度优先）。"""
    p = LineArtParams(semantic="ensemble")
    assert p.prenorm == "off"
    r = to_lineart(_img(), p)
    assert r.shape == (240, 320)


def test_prenorm_adaptive_changes_output():
    """prenorm=adaptive 归一化生效（输出与 off 不同）。"""
    img = _img()
    r_off = to_lineart(img, LineArtParams(semantic="ensemble",
                                          prenorm="off"))
    r_pre = to_lineart(img, LineArtParams(semantic="ensemble",
                                          prenorm="adaptive"))
    assert not bool((r_off == r_pre).all())


def test_prenorm_otsu_changes_output():
    """prenorm=otsu 档可用。"""
    r = to_lineart(_img(), LineArtParams(semantic="ensemble",
                                         prenorm="otsu"))
    assert r.shape == (240, 320)
    assert r.dtype == np.uint8


def test_prenorm_invalid_falls_back_off():
    """非法 prenorm 值回退 off（不静默走意外分支）。"""
    img = _img()
    r_off = to_lineart(img, LineArtParams(semantic="ensemble",
                                          prenorm="off"))
    r_bad = to_lineart(img, LineArtParams(semantic="ensemble",
                                          prenorm="nope"))
    assert bool((r_off == r_bad).all())


def test_prenorm_skipped_on_semantic_map():
    """semantic_map 路径跳过归一化（Android ink 图已归一化）。"""
    img = _img()
    sm = np.zeros((240, 320), np.uint8)
    sm[:, 160] = 255
    r_a = to_lineart(img, LineArtParams(semantic="ensemble", prenorm="off"),
                     semantic_map=sm)
    r_b = to_lineart(img, LineArtParams(semantic="ensemble",
                                        prenorm="adaptive"),
                     semantic_map=sm)
    assert bool((r_a == r_b).all())


def test_prenorm_normalize_output_contract():
    """prenorm_normalize 直接调用：同尺寸 BGR uint8 白底黑线极性。"""
    img = _img()
    out = prenorm_normalize(img, "adaptive")
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    # 白底：四角中值为亮
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    corners = [g[:8, :8].mean(), g[:8, -8:].mean(),
               g[-8:, :8].mean(), g[-8:, -8:].mean()]
    assert np.median(corners) > 128, "归一化输出应为白底"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
