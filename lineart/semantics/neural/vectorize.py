"""矢量转换去颜色：boolean mask → 矢量曲线 → 干净 boolean mask。

吸收图片转 CAD / R2V 矢量化领域技术组件：
- R2V-CAD: Savitzky-Golay 亚像素平滑 + 基元拟合 + 闭合保证
- SketchForge: 免训练逐图优化（本模块纯后处理不重训模型）
- Bezier Splatting: 沿曲线采样栅格化

与 v1.29.0 的关键架构区别：
- v1.29.0 在渲染**后**重矢量化再重 splat（lossy 重栅格化，丢墨）
- v1.29.1 在渲染**前**对 mask 做矢量转换（去颜色），只产出干净
  boolean mask，由原项目渲染路线（refine_and_render / _render_splat）
  做**唯一一次**抗锯齿光栅化。只有一次栅格化，不丢墨。

本函数输入 boolean mask（neural_postprocess 输出的滞回双脊线），
输出干净 boolean mask（轮廓平滑后的栅格化结果）。binary/shape 路线
在调用端跳过（与 sharpen_output 同语义）。
"""
import cv2
import numpy as np

# ─── Savitzky-Golay 卷积系数（预计算，无 scipy 依赖）───
# 窗口 5 阶 2：中心点系数
_SG_COEF = {
    (5, 2): np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0,
    (7, 2): np.array([-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0]) / 21.0,
}


def _sg_coef(window, order):
    key = (window, order)
    if key in _SG_COEF:
        return _SG_COEF[key]
    # 通用计算：最小二乘多项式拟合的中心点系数
    half = (window - 1) // 2
    xs = np.arange(-half, half + 1, dtype=np.float64)
    A = np.vander(xs, order + 1, increasing=True)
    Q, _ = np.linalg.qr(A)
    coef = Q[:, order] @ Q[:, order]  # 投影到最高阶
    # 平滑系数：拟合值在中心点 = 第 half 行的伪逆
    pinv = np.linalg.pinv(A)
    c = pinv[:, half]
    return c.astype(np.float64)


def _savgol_smooth(pts, window=5, order=2, closed=False):
    """Savitzky-Golay 平滑：(N,2) float32 → (N,2) float32。

    闭合轮廓首尾各补 (window-1)//2 个点做循环平滑；
    开放轮廓边缘反射。
    """
    n = len(pts)
    if n < window:
        return pts.copy()
    coef = _sg_coef(window, order)
    half = (window - 1) // 2
    if closed:
        ext = np.concatenate([pts[-half:], pts, pts[:half]])
    else:
        left = 2 * pts[0] - pts[1:half + 1][::-1]
        right = 2 * pts[-1] - pts[-half - 1:-1][::-1]
        ext = np.concatenate([left, pts, right])
    out = np.empty_like(pts, dtype=np.float64)
    for d in (0, 1):
        sig = ext[:, d].astype(np.float64)
        conv = np.convolve(sig, coef, mode='valid')
        out[:, d] = conv[:n]
    return out.astype(np.float32)


def _douglas_peucker(pts, eps):
    """Douglas-Peucker 简化：(N,2) float → (M,2) float，M<=N。"""
    n = len(pts)
    if n < 3:
        return pts.copy()
    start, end = pts[0], pts[-1]
    # 点到线段距离
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    seg_len = np.hypot(dx, dy)
    if seg_len < 1e-9:
        dist = np.hypot(pts[:, 0] - start[0], pts[:, 1] - start[1])
    else:
        dist = np.abs(dy * pts[:, 0] - dx * pts[:, 1]
                      + end[0] * start[1] - end[1] * start[0]) / seg_len
    idx = int(np.argmax(dist))
    max_dist = dist[idx]
    if max_dist > eps:
        left = _douglas_peucker(pts[:idx + 1], eps)
        right = _douglas_peucker(pts[idx:], eps)
        return np.concatenate([left[:-1], right])
    return np.array([start, end], dtype=np.float32)


def _fit_line(pts):
    """直线拟合：返回 (point, direction, max_error)。"""
    n = len(pts)
    if n < 2:
        return None
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = centered.T @ centered / n
    eig_val, eig_vec = np.linalg.eigh(cov)
    direction = eig_vec[:, -1]  # 主成分方向
    # error: perpendicular distance
    perp = np.abs(-direction[1] * (pts[:, 0] - mean[0])
                  + direction[0] * (pts[:, 1] - mean[1]))
    return mean, direction, float(perp.max())


def _fit_arc(pts):
    """圆弧拟合（最小二乘）：返回 (center, radius, max_error) 或 None。

    代数法：x^2+y^2+Dx+Ey+F=0 → center=(-D/2,-E/2), r=sqrt((D^2+E^2)/4-F)
    """
    n = len(pts)
    if n < 3:
        return None
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([x, y, np.ones(n)])
    b = -(x ** 2 + y ** 2)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    D, E, F = sol
    cx = -D / 2
    cy = -E / 2
    r2 = (D ** 2 + E ** 2) / 4 - F
    if r2 <= 0:
        return None
    r = float(np.sqrt(r2))
    dist = np.hypot(x - cx, y - cy)
    err = float(np.abs(dist - r).max())
    return np.array([cx, cy], dtype=np.float32), r, err


def _fit_primitives(pts, closed, line_eps=0.1, arc_eps=2.0):
    """基元拟合：折线段 → 直线/圆弧/折线。

    返回 list of segments，每段为 dict:
      {"type": "line"|"arc"|"poly", ...}

    line_eps=0.1：只接受真正共线的点（2 点误差 0，3+ 点共线误差≈0，
    L 形/矩形角点误差≥0.5 > 0.1 拒绝）。避免把整条轮廓拟合成一条对角线。
    """
    n = len(pts)
    if n < 2:
        return []
    # 闭合轮廓：补首点到末尾，使闭合段（末点→首点）被处理
    if closed:
        pts = np.concatenate([pts, pts[0:1]])
        n = len(pts)
    segments = []
    i = 0
    while i < n - 1:
        # 尝试直线（j 从长到短，含 j=i+1 即 2 点段）
        best = None
        for j in range(min(i + 8, n - 1), i, -1):
            seg = pts[i:j + 1]
            if len(seg) < 2:
                continue
            lf = _fit_line(seg)
            if lf is not None and lf[2] <= line_eps:
                best = ("line", j, lf)
                break
        if best:
            typ, j, lf = best
            segments.append({"type": "line", "pts": pts[i:j + 1].copy(),
                             "mean": lf[0], "dir": lf[1]})
            i = j
            continue
        # 尝试圆弧（含 j=i+2 即 3 点段）
        best = None
        for j in range(min(i + 12, n - 1), i + 1, -1):
            seg = pts[i:j + 1]
            if len(seg) < 3:
                continue
            af = _fit_arc(seg)
            if af is not None and af[2] <= arc_eps:
                best = ("arc", j, af)
                break
        if best:
            typ, j, af = best
            segments.append({"type": "arc", "pts": pts[i:j + 1].copy(),
                             "center": af[0], "radius": af[1]})
            i = j
            continue
        # fallback: 折线段（单步）
        segments.append({"type": "poly", "pts": pts[i:i + 2].copy()})
        i += 1
    # 闭合：首尾段如果是 line，检查能否合并共线段
    if closed and len(segments) >= 2:
        first = segments[0]
        last = segments[-1]
        if first["type"] == "line" and last["type"] == "line":
            d1 = first["dir"]
            d2 = last["dir"]
            if abs(abs(np.dot(d1, d2)) - 1.0) < 0.1:
                merged = np.concatenate([last["pts"], first["pts"][1:]])
                lf = _fit_line(merged)
                if lf is not None and lf[2] <= line_eps:
                    segments[0] = {"type": "line", "pts": merged,
                                   "mean": lf[0], "dir": lf[1]}
                    segments.pop()
    return segments
    return segments


def _rasterize_segments(canvas, segments, closed):
    """基元段栅格化到 boolean canvas（1px 宽，无抗锯齿）。

    line: cv2.line 两端
    arc: 沿弧采样点 → cv2.polylines
    poly: cv2.polylines
    闭合轮廓填充内部。
    """
    h, w = canvas.shape
    for seg in segments:
        pts = seg["pts"]
        if seg["type"] == "line":
            p0 = pts[0]
            p1 = pts[-1]
            cv2.line(canvas, tuple(np.round(p0).astype(int)),
                     tuple(np.round(p1).astype(int)), 1, 1)
        elif seg["type"] == "arc":
            center = seg["center"]
            r = seg["radius"]
            # 起止角
            p0 = pts[0] - center
            p1 = pts[-1] - center
            a0 = np.arctan2(p0[1], p0[0])
            a1 = np.arctan2(p1[1], p1[0])
            if closed:
                # 弧段方向：沿 pts 走向
                span = a1 - a0
                if span < 0:
                    span += 2 * np.pi
            else:
                span = a1 - a0
                if span > np.pi:
                    span -= 2 * np.pi
                elif span < -np.pi:
                    span += 2 * np.pi
            n_pts = max(2, int(abs(span) * r) + 2)
            angles = a0 + np.linspace(0, span, n_pts)
            xp = center[0] + r * np.cos(angles)
            yp = center[1] + r * np.sin(angles)
            pts_i = np.stack([xp, yp], axis=1).astype(np.int32)
            cv2.polylines(canvas, [pts_i], False, 1, 1)
        else:  # poly
            cv2.polylines(canvas, [pts.astype(np.int32)], False, 1, 1)
    # 闭合轮廓填充内部
    if closed:
        # 找所有轮廓并填充
        contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.fillPoly(canvas, contours, 1)


def vectorize_mask(mask):
    """矢量转换去颜色：boolean mask → 矢量曲线 → 干净 boolean mask。

    输入: boolean numpy array (True = ink)
    输出: boolean numpy array (True = ink, 干净矢量化 mask)

    流程:
    1. 找轮廓（cv2.findContours）
    2. 每条轮廓: Savitzky-Golay 平滑 → Douglas-Peucker 简化 → 基元拟合
    3. 栅格化回干净 boolean mask（1px 宽，闭合填充）
    4. 返回

    不做骨架化：保持滞回双脊线结构，渲染端 pair_edge_mask 配对取
    中点的既有路径不变（v1.17.1 设计契约）。本函数只平滑轮廓边缘
    （去颜色 = 去除栅格化锯齿伪影），不改变 mask 拓扑结构。
    """
    if not mask.any():
        return mask.copy().astype(bool)
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask.copy().astype(bool)
    canvas = np.zeros(mask.shape, np.uint8)
    for cnt in contours:
        pts = cnt.reshape(-1, 2).astype(np.float32)
        if len(pts) < 3:
            cv2.polylines(canvas, [pts.astype(np.int32)], True, 1, 1)
            continue
        # 闭合轮廓（findContours 返回闭合）
        smooth = _savgol_smooth(pts, window=5, order=2, closed=True)
        simplified = _douglas_peucker(smooth, eps=1.5)
        if len(simplified) < 2:
            continue
        segments = _fit_primitives(simplified, closed=True)
        # 面积保护：实心 blob（fill_ratio 低）的轮廓是外边界，平滑会
        # 收缩边界导致 fillPoly 丢面积。先栅格化到临时 canvas，检查
        # 填充面积是否 >= 原始 blob 面积的 90%；不达标则跳过该轮廓
        # 的矢量化（保留原始 mask 中对应区域，由后续 union 恢复）。
        tmp = np.zeros(mask.shape, np.uint8)
        _rasterize_segments(tmp, segments, closed=True)
        orig_area = int(cv2.contourArea(cnt))
        fill_area = int(tmp.sum())
        if orig_area > 0 and fill_area < orig_area * 0.9:
            # 实心 blob：不矢量化，跳过（原始 mask 区域由最终 union 保留）
            continue
        canvas |= tmp
    # 实心 blob 区域：原始 mask 中未被矢量化轮廓覆盖的部分直接保留
    # （面积保护回退——细线轮廓已被矢量化覆盖，实心 blob 保持原样）
    # 用原始 mask 与 canvas union：矢量化区域 + 未矢量化的实心区域
    result = canvas | m
    return result.astype(bool)
