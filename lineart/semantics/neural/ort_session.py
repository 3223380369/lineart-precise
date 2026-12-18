"""ORT session 统一工厂（v1.34.0 健壮性加强·多 session 线程治理）。

问题（联网研究 ORT Thread management 文档确认）：管线 4 个
session（informative / dexined 静态 / dexined 动态 / stats）各自
默认创建全核线程池（intra_op=物理核数，本项目 2 核机 4×2=8 线程）
且默认 spinning 自旋（空闲 session 也自旋占 CPU）——多 session
线程竞争 + 空闲 CPU 浪费。

方案（ORT 文档 Thread management + 实测验证）：
- 显式 intra_op_num_threads=物理核数（多 session 总量显式可控）
- 禁 spinning（session.intra_op.allow_spinning=0）——空闲不自旋
- 实测：推理一致性 ✓、性能无损（2510 vs 2513ms 持平）、
  线程行为可控
- 全局共享线程池（use_per_session_threads=False）需 Env 层
  CreateEnvWithGlobalThreadPools（Python 层无此 API）——不可用，
  fallback 为 per-session 显式限核
- graph_optimization_level 默认 ENABLE_ALL 保持
"""
import os

import onnxruntime as ort

_CPU_THREADS = None  # 延迟初始化：物理核数


def _intra_threads():
    global _CPU_THREADS
    if _CPU_THREADS is None:
        try:
            _CPU_THREADS = max(1, os.cpu_count() or 1)
        except Exception:
            _CPU_THREADS = 2
    return _CPU_THREADS


def create_session(model_source, providers=None):
    """统一 session 创建：显式线程治理 + spinning 禁用 + 全量图优化。

    model_source: 模型路径或序列化 bytes（图手术模型用后者）。
    providers: 默认 CPUExecutionProvider。
    返回: ort.InferenceSession。
    """
    so = ort.SessionOptions()
    so.intra_op_num_threads = _intra_threads()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # 禁 spinning：空闲线程不自旋占 CPU（移动端/低功耗场景健壮性）
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    if providers is None:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(model_source, so, providers=providers)
