"""参数定义：LineArtParams（管线全部可调参数的唯一来源）。

从 pipeline.py 拆出（第 9 轮结构重组）：pipeline 只做编排，
参数契约独立成模块，便于 CLI / API / 测试共享。
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class LineArtParams:
    mode: str = "antialiased"
    semantic: str = "fdog"  # fdog | xdog | adaptive | neural（ONNX 神经先验，需自备权重）| dexined（OpenCV INT8 边缘检测，精度更高）| ensemble（v1.22.0 三语义 noisy-OR 融合：dexined+neural+梯度，细节召回最高，需双权重）
    output: str = "grayscale"
    detail: float = 0.6  # 细节强度（仅传统语义链生效；neural/dexined/ensemble 神经链下无效，见 README 神经链调参说明）
    line_sensitivity: float = 0.5  # 线条灵敏度（仅传统语义链生效；神经链下无效）
    thickness: float = 1.0  # 线条粗细（仅传统链生效；神经链线宽由神经图响应决定，v1.22.0 数据集实证）
    denoise: float = 0.4
    illumination: float = 0.8
    coherence: float = 0.6
    smooth_radius: int = 3
    min_area: int = 10
    max_side: int = 4096
    gradient_gamma: float = 0.7
    n_colors: int = 8
    remove_grid: bool = False
    grid_period_min: int = 2
    remove_text: bool = False
    extract_centerline: bool = False
    auto_invert: bool = True
    gradient_method: str = "farid"
    subpixel_method: str = "gaussian"
    sharpen: float = 0.0  # 相干冲击锐化强度（0=off，1=全量；模糊输入推荐 0.5~0.8）
    sharpen_output: float = 0.3  # v1.28.0 输出锐化 unsharp mask（0=off；0.3 实测细线锐度 +8% IoU 零损，0.5 会令 10px 粗线收边 2px 故取 0.3；binary/shape 模式自动跳过）
    render_ss: int = 2   # 渲染超采样倍率（2=2x 画布 splat 后 INTER_AREA 下采样）
    consensus: bool = True  # 亚像素偏移邻域一致性滤波（剔除拟合离群）
    merge_edges: bool = True  # 粗线双边缘合并为线中心（结构保真）
    merge_gap: int = 20  # 边缘对合并最大搜索距离（像素，覆盖线宽 ~21px；v1.15.0：6→20，旧值下 8px+ 粗线双边缘配对失败退化为双线）
    bridge_gap: int = 8  # 断点桥接的最大距离（像素，沿 ETF 流场方向搜索）
    scene: str = "auto"  # auto | off | pixel | blueprint | sketch | lineart | photo
    adaptive_width: bool = True  # 自适应线宽：根据线类型（硬边/软线）调整 FWHM 阈值
    uniform_width: bool = False  # 统一线宽（v1.16.1）：合并粗线不按原图 FWHM 线宽展开，全部按 thickness 渲染（CAD 无级差线稿）
    render_mode: str = "splat"  # 渲染路线：splat 中心线重绘 | shape 外形保真（原图外形为主）
    shape_ink: str = "response"  # shape 路线墨度：response 语义响应 | source 原图浓淡 | flat 均匀黑
    shape_closing: int = 1  # shape 路线外形清理的闭运算尺寸（1=最小，保外形；0=关闭）
    neural_model: Optional[str] = None  # semantic="neural"/"dexined" 时的 ONNX 权重路径（None=自动搜索：环境变量 LINEART_NEURAL_MODEL/LINEART_DEXINED_MODEL / ~/.lineart/ 对应 onnx / 仓库 models/）
    dexined_scale: str = "auto"  # v1.21.0 semantic="dexined" 推理分辨率倍率：auto=场景路由（lineart/blueprint/pixel→2x 高分辨率，photo/sketch→1x）| "1" | "2"（2x 封顶 960x1280，清晰边缘定位 -43%/锐度 +95%，约 3.6x 慢）
    prenorm: str = "off"  # v1.31.0 R2V 式两阶段归一化前置（神经链入口）：任意图→白底黑线归一化图→神经二次提取。"off"=默认关闭（精度优先：标定判据不可靠不自动路由，v1.29.2/v1.29.4 教训）| "adaptive"（灰度渐变域水墨+24pp/素描+29pp，推荐）| "otsu"。线条域（anime 等已干净线条图）禁用（-21pp 破坏亚像素层次）。semantic_map 路径自动跳过（Android ink 图已归一化）
    directional_denoise: float = 0.0  # v1.33.0 结构张量方向一致性噪点抑制（数学模型·神经链后处理）：coherence=(λ1−λ2)/(λ1+λ2) 区分结构线（方向一致）与纹理噪点（方向随机），ink×(α+(1−α)·coh^γ)。0=off 默认 | 0.3=温和档实测（犬毛发墨占-33%/FWHM-37%，覆盖仅-2pp；海景/白兔/少女同效）| γ=1.0 固定。强抑制 0.15 覆盖大降禁用。仅神经链生效（semantic_map 路径同样适用）
    vectorize_mask: bool = False  # v1.29.4 默认关闭（v1.29.2 曾默认开启，v1.29.4 用户实测否决回退）。矢量转换去颜色：渲染前对 neural mask 做矢量化（Savitzky-Golay 轮廓平滑+基元拟合+fillPoly 栅格化）。v1.29.2 的召回增益（结构覆盖 +0.048）经锐度量化验证**来源于线粗化**：fillPoly 把滞回双脊线间隙填实成宽带，渲染线宽从脊线间距变为轮廓外沿（10 图实测 FWHM +11.8%，pencil_sketch +40%，Laplacian 方差 -2.9%）——召回↑=粗线覆盖更多边缘点，但主观模糊。bench 结构覆盖指标不衡量锐度，用户实测反馈优先。显式传 vectorize_mask=True 可开启（召回优先场景）
    xdog_k: float = 1.6  # v1.37.0 XDoG 双尺度比 k 参数化（CG 精修域实测）：k=2.2 五官实线闭合显著提升（analyzeImage 深度评估：瞳孔+高光点+下眼睑全保留、辫子编织实线刻画、结构增强非噪点）——CG/精修高光图推荐，scene="cg" 预设自动应用；默认 1.6 保持通用域既有行为
