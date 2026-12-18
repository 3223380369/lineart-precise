"""结构张量方向一致性噪点抑制（v1.33.0，数学模型·语义后处理）。

数学模型：结构张量 J = 高斯窗口内 [[Σgx², Σgx·gy],[Σgx·gy, Σgy²]]，
特征值 λ1≥λ2，coherence = (λ1−λ2)/(λ1+λ2+ε) ∈ [0,1]。
coherence→1：局部方向一致（结构线/轮廓）；coherence→0：方向随机
（毛发/草叶/浪花/发丝等纹理噪点）。

抑制式：ink' = ink × (α + (1−α)·coherence^γ)——α 为保底系数
（防结构线误杀），γ 控制抑制曲线。实测（33 张素材中的 4 张噪点
重灾区，α=0.3 γ=1.0）：墨占 -8~-33%（纹理噪点抑制）、FWHM
-25~37%（线更细锐）、结构覆盖仅 -0.7~-2.4pp（结构保留）。
γ=1.5 强抑制覆盖大降（-15~-45pp）过度——α=0.3 γ=1.0 为验证默认。
"""
import cv2
import numpy as np


def coherence_map(img_bgr, sigma=2.0):
    """结构张量方向一致性图 [0,1]（与输入同尺寸）。

    输入原图 BGR（结构张量来自原图梯度——纹理/结构的方向特征
    定义在原图域）。返回 float32 [0,1]，1=方向一致。
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)
    k = max(3, int(sigma * 3) | 1)
    jxx = cv2.GaussianBlur(gx * gx, (k, k), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (k, k), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (k, k), sigma)
    t = jxx + jyy
    d = jxx * jyy - jxy * jxy
    disc = np.sqrt(np.clip(t * t / 4.0 - d, 0, None))
    l1 = t / 2.0 + disc
    l2 = t / 2.0 - disc
    coh = (l1 - l2) / (l1 + l2 + 1e-6)
    return np.clip(coh, 0.0, 1.0)


def suppress_texture(ink, coh, alpha=0.3, gamma=1.0):
    """方向一致性加权抑制：ink' = ink × (α + (1−α)·coh^γ)。

    ink: [0,1] float 线稿概率图；coh: [0,1] 一致性图（同尺寸，
    不同尺寸时调用方先 resize）。
    alpha=0.3 gamma=1.0 为实测验证默认（温和档）。
    """
    weight = alpha + (1.0 - alpha) * np.power(np.clip(coh, 0, 1), gamma)
    return np.clip(ink * weight, 0.0, 1.0)
