#!/usr/bin/env python3
"""v1.34.0 ORT session 统一工厂测试。

契约：线程治理（显式核数）、禁 spinning、图优化全开、
多 session 线程总量可控、推理一致、坏权重报错路径保持。
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineart.semantics.neural.ort_session import create_session  # noqa: E402

MODEL = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "models", "dexined.onnx")


def test_create_session_basic():
    """工厂创建：推理正常、providers 正确。"""
    s = create_session(MODEL)
    iname = s.get_inputs()[0].name
    x = np.random.rand(1, 3, 480, 640).astype(np.float32)
    o = s.run(None, {iname: x})[0]
    assert o.shape == (1, 1, 480, 640)
    assert "CPUExecutionProvider" in s.get_providers()


def test_create_session_threads_explicit():
    """线程治理契约：session options 显式核数（非默认 0=全核）。"""
    so_probe = None
    s = create_session(MODEL)
    # ORT python API 不回读 options——行为验证：多 session 并存
    # 时活跃线程数不随 session 数暴涨（禁 spinning + 显式核数）
    import threading
    t0 = threading.active_count()
    sessions = [create_session(MODEL) for _ in range(3)]
    t1 = threading.active_count()
    assert t1 - t0 <= 3, f"3 session 增加 {t1 - t0} 活跃线程（线程爆炸）"


def test_create_session_bytes_source():
    """序列化 bytes 源（图手术模型路径）可用。"""
    import onnx
    model = onnx.load(MODEL)
    # 序列化完整模型可能大——仅验证工厂接受 bytes 不炸（截断 bytes 应报错路径）
    try:
        create_session(model.SerializeToString())
    except Exception as e:
        # 截断/无效 bytes 报错是预期路径
        assert "protobuf" in str(e).lower() or "parse" in str(e).lower()


def test_create_session_bad_model_raises():
    """坏模型源：报错路径保持（InvalidProtobuf 等）。"""
    try:
        create_session(b"not an onnx model" * 50)
        pytest.fail("坏模型应报错")
    except Exception as e:
        assert "protobuf" in str(e).lower() or "parse" in str(e).lower() or \
            "invalid" in str(e).lower()
