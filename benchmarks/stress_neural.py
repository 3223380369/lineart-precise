#!/usr/bin/env python3
"""神经链 + vectorize 路径专项压测（v1.29.3 健壮性升级）。

既有 stress_test.py（60 项）全走传统链默认参数；v1.29.2 起
vectorize_mask 默认开启（neural_source 路径），极端输入从未被压测。
本脚本覆盖：极端尺寸/极端内容 × ensemble、vectorize_mask 函数边界、
权重异常托底、内存稳定性、批量并发。

模块级自执行（勿经 pytest 运行）。
"""
import os
import sys
import time
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lineart import LineArtParams, to_lineart, to_lineart_batch  # noqa: E402
from lineart.semantics.neural.vectorize import vectorize_mask  # noqa: E402

results = []


def _mk(fn, shape=(64, 64)):
    m = np.zeros(shape, bool)
    fn(m)
    return m


def _mk_circle(shape, c, r):
    m = np.zeros(shape, bool)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    m[(yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= r * r] = True
    return m


def _mk_dots(shape, n):
    m = np.zeros(shape, bool)
    rng = np.random.default_rng(3)
    for _ in range(n):
        y, x = rng.integers(0, shape[0]), rng.integers(0, shape[1])
        m[y, x] = True
    return m


def _run_bad_weight():
    """坏权重文件经显式 neural_model 参数注入，验证 ensemble 托底降级不崩。"""
    tmp = tempfile.mkdtemp(prefix="lineart_bad_")
    bad = os.path.join(tmp, "dexined.onnx")
    with open(bad, "wb") as f:
        f.write(b"not an onnx file" * 100)
    out = to_lineart(E((96, 96)),
                     LineArtParams(semantic="ensemble", neural_model=bad))
    assert out is not None


def case(name, fn, timeout=120.0):
    t0 = time.perf_counter()
    try:
        fn()
        dt = time.perf_counter() - t0
        results.append((name, True, f"{dt * 1000:.0f}ms"))
        print(f"  [PASS] {name:36s} {dt * 1000:.0f}ms")
    except Exception as e:
        dt = time.perf_counter() - t0
        results.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"  [FAIL] {name:36s} {dt * 1000:.0f}ms {type(e).__name__}: {e}")


def case_expect(name, fn, exc, timeout=120.0):
    t0 = time.perf_counter()
    try:
        fn()
        results.append((name, False, "预期拒绝但未抛异常"))
        print(f"  [FAIL] {name:36s} 预期 {exc.__name__} 但未抛")
    except exc:
        results.append((name, True, "预期拒绝"))
        print(f"  [PASS] {name:36s} 预期拒绝 {exc.__name__}")
    except Exception as e:
        results.append((name, False, f"异常类型不符: {type(e).__name__}: {e}"))
        print(f"  [FAIL] {name:36s} 异常类型不符 {type(e).__name__}: {e}")


def E(shape, mode="noise"):
    """神经链压测图生成器：shape=(h,w)。"""
    h, w = shape
    rng = np.random.default_rng(7)
    if mode == "black":
        return np.zeros((h, w, 3), np.uint8)
    if mode == "white":
        return np.full((h, w, 3), 255, np.uint8)
    if mode == "noise":
        return rng.integers(0, 256, (h, w, 3), np.uint8)
    if mode == "checker":
        yy, xx = np.mgrid[0:h, 0:w]
        g = (((yy // 4) + (xx // 4)) % 2 * 255).astype(np.uint8)
        return np.stack([g] * 3, axis=2)
    if mode == "lines":
        img = np.full((h, w, 3), 255, np.uint8)
        for y in range(0, h, max(4, h // 12)):
            cv2.line(img, (0, y), (w, y), (0, 0, 0), 1)
        return img
    raise ValueError(mode)


print("== A. 极端尺寸 × ensemble（vectorize 默认开启）==")
for shape in [(1, 1), (2, 2), (7, 5), (17, 23), (48, 64), (64, 64),
              (127, 129), (256, 256), (512, 384)]:
    case(f"ensemble {shape[0]}x{shape[1]} 噪声",
         lambda s=shape: to_lineart(E(s), LineArtParams(semantic="ensemble")))
for shape in [(2048, 64), (64, 2048)]:
    case(f"ensemble 长条 {shape[0]}x{shape[1]}",
         lambda s=shape: to_lineart(E(s), LineArtParams(semantic="ensemble")))

print("== B. 极端内容 × ensemble ==")
for mode in ["black", "white", "checker", "lines"]:
    case(f"ensemble 256x256 {mode}",
         lambda m=mode: to_lineart(E((256, 256), m),
                                   LineArtParams(semantic="ensemble")))

print("== C. vectorize_mask 函数边界（直接测）==")
case("vec 空 mask 全 False", lambda: vectorize_mask(np.zeros((64, 64), bool)))
case("vec 全墨 mask 全 True",
     lambda: vectorize_mask(np.ones((64, 64), bool)))
case("vec 单像素 mask",
     lambda: vectorize_mask(_mk(lambda m: m.__setitem__((32, 32), True))))
case("vec 单行 mask",
     lambda: vectorize_mask(_mk(lambda m: m.__setitem__((32, slice(10, 54)),
                                                        True))))
case("vec 十字 mask",
     lambda: vectorize_mask(_mk(lambda m: (m.__setitem__((32, slice(8, 56)),
                                                         True),
                                           m.__setitem__((slice(8, 56), 32),
                                                         True)))))
case("vec 大实心圆（面积保护路径）",
     lambda: vectorize_mask(_mk_circle((96, 96), (48, 48), 40)))
case("vec 密集噪点 mask（千级轮廓）",
     lambda: vectorize_mask(_mk_dots((128, 128), 800)))
case("vec 1x1 mask", lambda: vectorize_mask(np.ones((1, 1), bool)))
case("vec 极长细线 mask（2048 宽）",
     lambda: vectorize_mask(_mk(lambda m: m.__setitem__((4, slice(0, 2048)),
                                                        True),
                                shape=(8, 2048))))

print("== D. 极端内容 × ensemble+显式 vectorize 开关对照 ==")
case("ensemble 全白 + vec=False",
     lambda: to_lineart(E((256, 256), "white"),
                        LineArtParams(semantic="ensemble",
                                      vectorize_mask=False)))
case("ensemble 全黑 + vec=False",
     lambda: to_lineart(E((256, 256), "black"),
                        LineArtParams(semantic="ensemble",
                                      vectorize_mask=False)))

print("== E. 权重异常托底 ==")
case("损坏 onnx 权重 → ensemble 托底降级",
     lambda: _run_bad_weight())

print("== F. 内存稳定性（20 连发泄漏检测）==")


def mem_loop():
    import resource
    img = E((320, 426))
    p = LineArtParams(semantic="ensemble")
    for _ in range(20):
        to_lineart(img, p)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    assert peak < 3500, f"峰值 RSS {peak:.0f}MB 超 3.5GB 预算"


case("ensemble 20 连发 320x426 内存峰值 <3.5GB", mem_loop, timeout=600)

print("== G. 批量并发 ==")
case("to_lineart_batch 6 张 128x128 ensemble",
     lambda: to_lineart_batch([E((128, 128)) for _ in range(6)],
                              LineArtParams(semantic="ensemble"),
                              n_workers=3))
case("to_lineart_batch 混合尺寸 ensemble",
     lambda: to_lineart_batch([E((96, 96)), E((64, 128)), E((128, 64))],
                              LineArtParams(semantic="ensemble"),
                              n_workers=2))

print()
fails = [r for r in results if not r[1]]
print(f"总计 {len(results)} 项，失败 {len(fails)} 项")
for name, _, msg in fails:
    print(f"  FAIL: {name}  {msg}")
sys.exit(1 if fails else 0)
