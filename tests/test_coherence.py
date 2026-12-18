#!/usr/bin/env python3
"""v1.33.0 结构张量方向一致性噪点抑制（coherence）测试。

数学契约 + 端到端集成契约（33 张素材中的噪点重灾区实测：
温和档 α=0.3 墨占 -8~-33%、FWHM -25~37%、覆盖仅 -0.7~-2.4pp）。
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineart import LineArtParams, to_lineart  # noqa: E402
from lineart.semantics.neural.coherence import (coherence_map,  # noqa: E402
                                                suppress_texture)

IMG = None


def _img():
    global IMG
    if IMG is None:
        p = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "demo", "bench", "ink_guofeng.png")
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        IMG = cv2.resize(img, (320, 240))
    return IMG


def test_coherence_map_range_and_shape():
    """coherence 图：[0,1] float32、同尺寸。"""
    img = _img()
    coh = coherence_map(img)
    assert coh.shape == img.shape[:2]
    assert coh.dtype == np.float32
    assert coh.min() >= 0.0 and coh.max() <= 1.0


def test_coherence_high_on_straight_edge():
    """数学契约：直边区域 coherence 高（方向一致）。"""
    img = np.full((64, 64, 3), 255, np.uint8)
    img[:, 32] = (0, 0, 0)  # 垂直黑线（方向一致）
    coh = coherence_map(img)
    # 线两侧的过渡区方向一致
    assert float(coh[28:36, 26:38].mean()) > 0.3


def test_coherence_low_on_isotropic_noise():
    """数学契约：各向同性噪声区 coherence 低（方向随机）。"""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 64, 3), np.uint8)
    coh = coherence_map(img)
    assert float(coh.mean()) < 0.5


def test_suppress_texture_alpha_bounds():
    """抑制式边界：alpha=1 不变、alpha=0 全乘 coh。"""
    ink = np.full((16, 16), 0.8, np.float32)
    coh = np.full((16, 16), 0.5, np.float32)
    a1 = suppress_texture(ink, coh, alpha=1.0)
    assert np.allclose(a1, ink)
    a0 = suppress_texture(ink, coh, alpha=0.0)
    assert np.allclose(a0, ink * 0.5)


def test_pipeline_directional_denoise_reduces_ink():
    """端到端：directional_denoise=0.3 墨量下降（噪点抑制生效）。"""
    img = _img()
    r_off = to_lineart(img, LineArtParams(semantic="ensemble"))
    r_den = to_lineart(img, LineArtParams(semantic="ensemble",
                                          directional_denoise=0.3))
    assert (r_den < 128).sum() < (r_off < 128).sum()


def test_pipeline_directional_denoise_negative_falls_back():
    """负值回退 off（与 prenorm 同式容错）。"""
    img = _img()
    r_off = to_lineart(img, LineArtParams(semantic="ensemble"))
    r_bad = to_lineart(img, LineArtParams(semantic="ensemble",
                                          directional_denoise=-0.5))
    assert bool((r_off == r_bad).all())


def test_pipeline_default_off_unchanged():
    """默认 0=off——不改变既有行为。"""
    p = LineArtParams(semantic="ensemble")
    assert p.directional_denoise == 0.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
