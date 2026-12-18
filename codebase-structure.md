# lineart-precise Codebase 文档

> 📁 本文档为项目总览：技术栈、目录结构、关键模块与开发命令。当前版本 v1.29.2（pyproject.toml / git HEAD 158a549）。主源码树展开未超过 40 行，无需拆分子文档。

## 1. 技术栈

- **Python >= 3.9**（来自 pyproject.toml `requires-python`；当前工作区实测 Python 3.12.5，解释器路径 `/opt/cloud/devTools/python/3.12.5/bin/python3`）
- **包管理器 / 构建后端**：pip + setuptools >= 61（pyproject.toml `[build-system]`，build-backend = setuptools.build_meta，纯 Python 包无编译步骤）
- **核心依赖**：opencv-python-headless >= 4.5 + numpy >= 1.20（传统 CV 算法链零深度学习依赖，离线可用）
- **神经语义依赖**：onnxruntime（**函数内延迟导入**——未安装时 import 不崩，传统语义 fdog/xdog/adaptive 完整可用；神经语义 neural/dexined/ensemble 需自装）。**不进 pyproject core dependencies 是有意设计**：纯传统用户不强制 60MB+ 运行时；桌面 EXE（PyInstaller lineart.spec）内置双权重 + ORT 开箱即用
- **可选加速**：numba >= 0.58（JIT 加速 ETF 与 `_shift`，未安装自动回退纯 NumPy）
- **测试**：pytest >= 7（`[tool.pytest.ini_options]` testpaths = ["tests"]，**160 项**）
- **GUI**：tkinter（标准库，实时预览调参）

## 2. 项目目录结构

```
lineart-precise/
├── lineart/            # 主包：图片 → 白底黑线高精度转换管线，「语义-定位解耦」架构（优先级：精度 > 清晰度 > 性能）；公共 API（to_lineart / to_lineart_batch / LineArtParams）与 CLI 入口在包顶层
│   ├── preprocess/     # 预处理层：任意输入 → 干净灰度场——底色检测与黑/白/灰/蓝图自适应反转、1/8 尺度光照归一化、导向滤波保边去噪、MSER+inpainting 文字区域去除、相干冲击锐化（检测/定位数据流分离）
│   ├── semantics/      # 语义层：灰度 → 线响应图，判定「哪里有线」（可插拔）——ETF 流场 + FDoG 流线语义、多尺度软阈值 XDoG、Sauvola 自适应阈值、神经先验包（5 模块，见下）
│   │   └── neural/     # 神经语义包（5 模块）：informative=informative-drawings 分块/全局归一化推理（含 _stats_input_image 超宽图统计降采样保护）、dexined=INT8 边缘+bias 反量化/动态尺寸两层图手术、ensemble=三语义 gated noisy-OR 融合（默认语义）、postprocess=共用后处理链（滞回双脊线，不做骨架化）、vectorize=v1.29.1 矢量转换去颜色（Savitzky-Golay 轮廓平滑+基元拟合+面积保护，v1.29.2 默认开启）
│   ├── localization/   # 定位与渲染层：线响应 → 亚像素线稿——Farid/Sobel 梯度、梯度验证/NMS/滞回/骨架/连通域清理、断线桥接、亚像素精化（抛物线/高斯/Zernike+中值共识）、粗线双边缘合并、抗锯齿 splat 渲染 + shape 外形保真渲染双路线
│   ├── io/             # 读写与导出子包：图像读写（中文路径/RGBA 合成白底）、SVG 矢量输出、视频/GIF 逐帧处理
│   └── gui/            # tkinter 实时预览 GUI（v1.32.0 动态全屏自适应）：
                     #   启动按屏幕比例 90%（上限 1600×1000）居中，F11 全屏
                     #   切换，minsize 960×640，面板宽度随屏幕自适应；
                     #   控件覆盖 params 全部用户可调字段（语义/场景/输出/
                     #   推理倍率/prenorm/vectorize_mask + 传统链滑动条），
                     #   后台线程转换防 UI 冻结，视频首帧预览，selfcheck 入口
├── models/             # 双 ONNX 权重（仓库内置）：lineart.onnx 17MB（informative-drawings）+ dexined.onnx 45MB（DexiNed INT8）；神经语义自动搜索顺序：环境变量 → ~/.lineart/ → 仓库 models/
├── android/            # Android APK 工程（versionCode 31 / versionName 1.29.2）：管线与桌面版同源，选图→调参→转换→保存，双权重 ensemble 默认
├── tests/              # 单元测试（pytest，**179 项**）：亚像素精度、场景路由、粗线合并结构保真、shape 路线回归、selfcheck 14 项、神经语义分块/融合/噪线契约、DexiNed INT8 与 scale 路由、vectorize_mask 矢量化契约（16 项）、健壮性守护 TestRobustness（极小图/坏权重托底）、prenorm 归一化前置契约（6 项）、coherence 结构张量噪点抑制契约（7 项）、ort_session 统一工厂契约（4 项）
├── benchmarks/         # 基准脚本（4 个活跃 + archive/ 归档）：perf_v13.py 六节精度基准、stress_test.py 60 项传统链压测、**stress_neural.py 30 项神经链+矢量化专项压测（v1.29.3）**、**thinline_route.py 细线截图场景路由标定（v1.30.0）**、**prenorm_calib.py 归一化前置判据标定（v1.31.0）**、**domain_calib.py 分域路由标定（v1.31.1）**、bench_shape_route.py
├── demo/               # 演示与基准：samples/ 14 张官方样本、bench/ **170 张参数优化基准图**（4 张合成带真值 + 166 张真实图：82 张 picsum 下载 + 54 张 OpenCV 官方样本库 + 30 张混合真实/合成）、bench_eval.py 基准评估（GT F1 / 结构覆盖/噪率/墨占/碎片）、gen_bench.py 合成器
├── pyproject.toml      # 包元数据 + 依赖声明（core: opencv+numpy；accel: numba；dev: pytest）+ 打包子包声明 + pytest 配置
├── requirements.txt    # 运行依赖清单（numba 注释可选；onnxruntime 神经链需自装，EXE 内置）
├── lineart.spec        # PyInstaller 打包配置（桌面 EXE：内置双权重 + ORT）
├── repack_dexined_dyn.py # DexiNed 动态尺寸 ONNX 重打包工具（两层图手术）
├── run_lineart.py      # 源码直跑入口
├── codebase-structure.md # 本文档
└── README.md           # 项目文档：架构说明、参数表、精度实测、v1.0.0 起重构历史
```

### 关键模块说明

- **lineart/pipeline.py**（560 行）— 主管线编排：预处理 → 语义 → 定位 → 渲染全流程调度，含场景自适应分支、`_render_canvas_gray` 神经链渲染中枢（neural_postprocess → vectorize_mask → _render_grayscale）、渲染双路线（splat / shape）分流、灰度/二值输出与批量 API
- **lineart/params.py** — 参数契约：LineArtParams 为全部管线参数唯一来源。关键参数：`semantic`（默认 fdog，ensemble=三语义融合）、`vectorize_mask`（v1.29.2 默认 True，116 图实测 108 胜 4 平 0 负）、`sharpen_output=0.3`（v1.28.0，0.4/0.15 实测无收益）、`dexined_scale`（v1.21.0 auto 场景路由）。CLI（__main__.py）/ API / Android bridge / 测试四方共享
- **lineart/scenes.py** — 场景自动检测与参数适配：5 种场景（sketch / blueprint / pixel / lineart / photo），驱动 dexined_scale 推理分辨率路由（lineart/blueprint/pixel→2x）
- **lineart/semantics/neural/** — 神经语义包（5 模块，见目录树）：`vectorize.py` 是 v1.29.1 新增的渲染前矢量化阶段（吸收 R2V-CAD/SketchForge/Bezier Splatting 技术组件；注意：渲染**后**重矢量化是 lossy 的，v1.29.0 已否决回退——架构位置决定成败）
- **lineart/localization/** — 定位与渲染层（7 模块）：gradient、edges、connectivity、refine、merge、render、render_shape
- **lineart/preprocess/** — 预处理层（5 模块）：background、illumination、denoise、text、shock
- **lineart/io/** — 读写与导出：图像读写、svg_export、video
- **lineart/selfcheck.py** — 功能可用性自检（14 项端到端，核心项失败退出码 1）；CLI `--selfcheck`，CI 产物级门禁
- **lineart/common.py** — 公共工具（双线性采样/splat、形态学、连通域）；**color.py** — 多色线分离与颜色保留渲染

## 3. 开发命令（核心）

### 测试命令（分批进程隔离跑——单进程跑全量重测试类会 OOM）

```bash
# 全量收集
python3 -m pytest tests/ --collect-only -q   # 160 项

# 分批（推荐按测试类拆分，重测试类单进程隔离）
python3 -m pytest tests/test_precision.py tests/test_scenes.py -q
python3 -m pytest tests/test_neural_semantic.py::TestEnsembleSemantic -q   # 权重相关，重
python3 -m pytest tests/test_neural_semantic.py::TestDexiNedScale -q       # 权重相关，重
```

### 基准与质量门禁

```bash
# 116 图参数优化基准（GT 图 F1 + 真实图结构覆盖/噪率/墨占/碎片）
python3 demo/bench_eval.py

# 功能可用性自检：14 项端到端（CI 用打包产物跑此项作发布门禁）
python -m lineart --selfcheck
```

### 运行 / 启动命令

```bash
# 单张转换（ensemble 三语义融合，内置权重开箱即用）
python -m lineart photo.jpg -o lineart.png --semantic ensemble

# 矢量转换去颜色（v1.29.2 默认开启；显式关闭回退旧行为）
python -m lineart in.jpg -o out.png --semantic ensemble --vectorize-mask

# DexiNed 高分辨率推理路由
python -m lineart in.jpg -o out.png --semantic dexined --dexined-scale auto

# 外形保真渲染路线 / SVG 矢量输出 / GUI
python -m lineart in.jpg -o out.png --render-mode shape --shape-ink source
python -m lineart in.jpg -o out.svg --output-svg
python -m lineart --gui
```

> 注：README 中命令统一写作 `python`；本工作区解释器为 `/opt/cloud/devTools/python/3.12.5/bin/python3`（Python 3.12.5）。CLI 全部参数说明见 README.md > 参数表。

## 4. 开发环境（简要）

### 前置要求

- Python >= 3.9（当前工作区 3.12.5）
- 传统链：pip 装 opencv-python-headless + numpy 即完整可用（离线）
- 神经链（ensemble 默认）：额外 `pip install onnxruntime`；权重仓库 models/ 已内置，无需下载
- 无需数据库 / GPU / 网络（CPU 推理；2 核小内存机可跑但须分批测试）

### 配置说明

- `pyproject.toml` — 包元数据、打包子包声明、core/accel/dev 依赖组、pytest testpaths；onnxruntime 不进 core 是有意设计（延迟导入可选增强）
- `requirements.txt` — 运行依赖清单（numba 注释可选）
- `lineart.spec` — PyInstaller EXE 打包（双权重 + ORT 内置）
- 无 `.env` / 数据库 / 外部服务配置文件

## 5. 版本结构变更摘要（v1.19.1 → v1.29.2）

- v1.21.0 dexined_scale 场景路由参数；v1.22.0 ensemble 默认语义 + neural 拆包；v1.24.0 桌面 EXE 内置双权重 + ORT；v1.28.0 sharpen_output 输出锐化；v1.29.1 vectorize.py 渲染前矢量化（新增第 5 模块）；v1.29.2 vectorize_mask 默认开启（116 图参数优化）
- 完整重构历史见 README.md > 重构历史；版本变更明细见 RELEASE_NOTES.md
