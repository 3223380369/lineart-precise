"""R2V 式两阶段归一化前置（v1.31.0，prenorm 显式启用）。

架构（用户提案，灰度渐变域实测验证）：任意图 → R2V 式预处理
（保边去噪 + 底色自适应反转 + 二值化 + 断线修复 + 软边）→
白底黑线归一化图 → 神经语义二次提取。

实测标定（demo/bench 4 GT 图，640px，ensemble）：
- 灰度渐变域：ink_guofeng（水墨）+24pp、pencil_sketch（素描）+29pp、
  landscape_syn +24pp——神经链对归一化白底黑线输入响应显著更好
- 线条域：anime_manga -21pp（已干净的线条图，二值化破坏亚像素层次）
- 判据可靠性不足（渐变差/中间调占比均无区分度，4 样本标定），
  故 **默认 off、显式 opt-in**（precision-first：自动误伤代价大，
  v1.29.2/v1.29.4 教训）——灰度域用户显式开启获增益。

参考：R2V-CAD src/processing/preprocessor.py（OTSU/adaptive 二值化、
Bilateral 保边去噪、repair_broken_lines 闭补断+开补偿）。
"""
import cv2
import numpy as np

from ...preprocess.background import normalize_background


def prenorm_normalize(img_bgr, method="adaptive", soft_edge=True):
    """任意图 → 白底黑线归一化灰度图（BGR 返回）。

    组合链（R2V preprocessor 思想 + lineart background 机制）：
    1. Bilateral 保边去噪（灰度域，R2V denoise 思想）
    2. 底色检测 + 自适应反转（深底白线图翻白底——lineart 机制）
    3. OTSU / adaptive 二值化（背景纯白化 + 图形黑化）
    4. 断线修复（MORPH_CLOSE 补断 + MORPH_OPEN 补偿防膨胀）
    5. soft_edge=True 时 3x3 轻高斯（模拟抗锯齿软边，避免硬二值
       喂神经链的信息断层）

    method: "otsu" | "adaptive"（adaptive 实测整体优于 otsu）
    返回: BGR uint8 归一化图（与输入同尺寸）
    """
    # 1. 灰度域保边去噪
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 60, 60)
    # 2. 底色自适应反转（深底白线 → 白底黑线；白底图恒等）
    norm, _need_inv, _mode = normalize_background(img_bgr)
    norm_gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    norm_gray = cv2.bilateralFilter(norm_gray, 5, 60, 60)
    # 3. 二值化（白底黑线：dark→0，light→255）
    if method == "otsu":
        _, bw = cv2.threshold(norm_gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # adaptive：局部对比自适应，实测整体优于 otsu
        bw = cv2.adaptiveThreshold(norm_gray, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 21, 5)
    # 4. 断线修复（R2V repair_broken_lines 同式）
    k = np.ones((3, 3), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=1)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k, iterations=1)
    # 5. 软边输出
    if soft_edge:
        bw = cv2.GaussianBlur(bw, (3, 3), 0.6)
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
